"""Per-HDU candidate mining and line geometry for ``curate_trail_truth``.

Each HDU is mined independently (one ``mine_hdu`` job per process): proposers
find candidates, PCA re-measures their geometry, the off-line profile measures
them independently, and the shared-CRVAL TAN WCS maps each line into the mosaic
tangent plane.
"""

from __future__ import annotations

import contextlib
import io
import math

import fitsio
import numpy as np
import yaml
from scipy import ndimage as ndi

from benchmarks._internals import detect_streaks_houghpeaks
from weightmask.background import estimate_background
from weightmask.streaks import detect_streaks

#: MegaCam's 0.185"/pixel gives 5.194e-05 deg/pixel (the header CD value).  Used
#: only to turn mosaic tolerances into pixels a reviewer can sanity-check.
DEG_PER_MOSAIC_PX = 5.194e-05


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _normalise_normal(nx: float, ny: float) -> tuple:
    """Return a unit normal with a canonical sign so lines compare directly."""
    norm = math.hypot(nx, ny)
    if norm <= 0:
        return (0.0, 0.0)
    nx, ny = nx / norm, ny / norm
    if nx < 0 or (nx == 0.0 and ny < 0):
        nx, ny = -nx, -ny
    return (float(nx), float(ny))


def angle_between(normals_a, normals_b) -> float:
    """Angle in degrees between two unit normals (sign-insensitive)."""
    dot = abs(normals_a[0] * normals_b[0] + normals_a[1] * normals_b[1])
    return float(math.degrees(math.acos(min(1.0, max(-1.0, dot)))))


def clip_line_to_shape(point, direction, shape):
    """Clip an infinite line to the image rectangle. Returns None if outside."""
    h, w = shape
    x0, y0 = float(point[0]), float(point[1])
    dx, dy = float(direction[0]), float(direction[1])
    ts = []
    if abs(dx) > 1e-12:
        for x in (0.0, w - 1.0):
            ts.append((x - x0) / dx)
    if abs(dy) > 1e-12:
        for y in (0.0, h - 1.0):
            ts.append((y - y0) / dy)
    pts = []
    for t in ts:
        x, y = x0 + t * dx, y0 + t * dy
        if -1e-6 <= x <= w - 1 + 1e-6 and -1e-6 <= y <= h - 1 + 1e-6:
            pts.append((x, y))
    if len(pts) < 2:
        return None
    best = None
    best_d = -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            if d > best_d:
                best_d, best = d, (pts[i], pts[j])
    if best_d <= 1.0:
        return None
    return best


def _bilinear(image, xs, ys):
    """Bilinear sample at fractional ``(xs, ys)`` with edge clamping."""
    h, w = image.shape
    xs = np.clip(xs, 0.0, w - 1.000001)
    ys = np.clip(ys, 0.0, h - 1.000001)
    x0 = np.floor(xs).astype(np.intp)
    y0 = np.floor(ys).astype(np.intp)
    fx = xs - x0
    fy = ys - y0
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bot = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return top * (1.0 - fy) + bot * fy


def _mad_std(values) -> float:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def geometry_from_header(header) -> dict | None:
    """Extract the per-CCD tangent-plane map from a MegaCam science header.

    Returns ``None`` when the WCS keywords needed to place the CCD in the shared
    mosaic frame are absent -- such HDUs cannot take part in the cross-CCD layer
    and are reported as WCS-less rather than guessed at.
    """
    required = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")
    keys = {name: header.get(name) for name in required}
    if any(value is None for value in keys.values()):
        return None
    return {
        "crval": [float(keys["CRVAL1"]), float(keys["CRVAL2"])],
        # FITS is 1-indexed; array coordinates are 0-indexed.
        "crpix": [float(keys["CRPIX1"]) - 1.0, float(keys["CRPIX2"]) - 1.0],
        "cd": [
            [float(keys["CD1_1"]), float(keys["CD1_2"])],
            [float(keys["CD2_1"]), float(keys["CD2_2"])],
        ],
        "ctypes": [str(header.get("CTYPE1", "")), str(header.get("CTYPE2", ""))],
    }


def ccd_to_mosaic(points, geom):
    """Map 0-indexed CCD pixels to the shared tangent-plane frame (degrees)."""
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    dx = points[:, 0] - geom["crpix"][0]
    dy = points[:, 1] - geom["crpix"][1]
    cd = np.asarray(geom["cd"], dtype=np.float64)
    xi = cd[0, 0] * dx + cd[0, 1] * dy
    eta = cd[1, 0] * dx + cd[1, 1] * dy
    return np.column_stack([xi, eta])


def line_to_mosaic(point, direction, geom):
    """Transform a CCD-frame line into the mosaic frame as ``(normal, offset)``.

    The pair is canonicalised *jointly*: ``(n, d)`` and ``(-n, -d)`` describe the
    same line, and a line must be flipped in both or neither.  Canonicalising the
    normal alone is unsound here, because MegaCam chips are mirrored in ``CD1_1``
    -- which flips the mosaic direction of a chip-vertical line and hence the
    sign of its offset.  Flipping the normal without the offset would then make
    two chip-vertical lines on *opposite sides* of the mosaic compare as equal,
    which is exactly what a first pass of this tool did (it produced sixteen
    bogus "cross-CCD" trail groups from pairs of bad columns at +-xi).
    """
    mosaic_point = ccd_to_mosaic([point], geom)[0]
    cd = np.asarray(geom["cd"], dtype=np.float64)
    mosaic_dir = cd @ np.asarray(direction, dtype=np.float64)
    norm = float(np.hypot(*mosaic_dir))
    if norm <= 0:
        return None
    mosaic_dir = mosaic_dir / norm
    nx, ny = -mosaic_dir[1], mosaic_dir[0]
    length = math.hypot(nx, ny)
    if length <= 0:
        return None
    nx, ny = nx / length, ny / length
    offset = float(nx * mosaic_point[0] + ny * mosaic_point[1])
    if nx < 0 or (nx == 0.0 and ny < 0):
        nx, ny, offset = -nx, -ny, -offset
    return {"normal": [float(nx), float(ny)], "offset_deg": offset}


# --------------------------------------------------------------------------- #
# measurement
# --------------------------------------------------------------------------- #
def longest_support_run(profile, threshold=4.0, max_gap_samples=5):
    """Longest near-contiguous run above ``threshold``; returns (span, start, peak).

    A short trail clipped to the image's full chord gives a tiny fraction-above
    even when the trail is unmistakable, so the curation rule uses this run
    length rather than a fraction of the chord.
    """
    profile = np.asarray(profile)
    hits = np.nonzero(profile > threshold)[0]
    if hits.size == 0:
        return 0, 0, 0.0
    breaks = np.nonzero(np.diff(hits) > max_gap_samples + 1)[0] + 1
    runs = np.split(hits, breaks)
    best = max(runs, key=lambda run: int(run[-1] - run[0]))
    span = int(best[-1] - best[0] + 1)
    segment = profile[best[0] : best[-1] + 1]
    return span, int(best[0]), float(np.max(segment))


def _independent_line_stats(data_sub, point, direction, shape, offsets=(25.0, 60.0), threshold=4.0):
    """Measure the ridge along a candidate line from the pixels, not from the mask."""
    clipped = clip_line_to_shape(point, direction, shape)
    if clipped is None:
        return None
    (x0, y0), (x1, y1) = clipped
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(int(length), 8)
    t = np.linspace(0.0, 1.0, n)
    xs = x0 + (x1 - x0) * t
    ys = y0 + (y1 - y0) * t
    perpendicular = np.array([-direction[1], direction[0]], dtype=np.float64)

    on_line = _bilinear(data_sub, xs, ys)
    background = []
    for offset in offsets:
        background.append(_bilinear(data_sub, xs + offset * perpendicular[0], ys + offset * perpendicular[1]))
        background.append(_bilinear(data_sub, xs - offset * perpendicular[0], ys - offset * perpendicular[1]))
    background = np.concatenate(background)
    background = background[np.isfinite(background)]
    if background.size == 0:
        return None
    bg_median = float(np.median(background))
    bg_sigma = _mad_std(background) or (float(np.std(background)) or 1e-6)
    z = (on_line - bg_median) / bg_sigma
    z[~np.isfinite(z)] = -np.inf
    spacing_px = length / max(n - 1, 1)
    span, start, peak = longest_support_run(z, threshold)
    return {
        "length_px": float(length),
        "n_samples": int(n),
        "z_max": float(np.max(z)),
        "z_median": float(np.median(z)),
        "frac_above_4": float(np.mean(z > 4.0)),
        "support_samples": int(span),
        "support_px": float(span * spacing_px),
        "support_start_px": float(start * spacing_px),
        "support_peak_z": float(peak),
        "bg_median_counts": float(bg_median),
        "bg_sigma_counts": float(bg_sigma),
    }


def _pca_line(xs, ys):
    """PCA a set of pixels; returns the point, unit direction and the two sigmas."""
    px = np.asarray(xs, dtype=np.float64)
    py = np.asarray(ys, dtype=np.float64)
    mx, my = float(px.mean()), float(py.mean())
    dx = px - mx
    dy = py - my
    cov = np.array(
        [
            [float(np.mean(dx * dx)), float(np.mean(dx * dy))],
            [float(np.mean(dx * dy)), float(np.mean(dy * dy))],
        ]
    )
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction = -direction
    major = float(math.sqrt(max(eigenvalues.max(), 0.0)))
    minor = float(math.sqrt(max(eigenvalues.min(), 0.0)))
    along = dx * direction[0] + dy * direction[1]
    return {
        "point": [mx, my],
        "direction": [float(direction[0]), float(direction[1])],
        "normal": list(_normalise_normal(-direction[1], direction[0])),
        "n_mask_px": int(px.size),
        "rms_along_px": major,
        "rms_across_px": minor,
        "width_px": float(4.0 * minor),
        "length_px": float(4.0 * major),
        "span_along_px": float(along.max() - along.min()),
        "elongation": float(major / minor) if minor > 0 else float("inf"),
    }


def _measure_candidate(mask, candidate_normal, candidate_offset, cx, cy, corridor_px):
    """Re-measure one candidate's geometry from the mask pixels behind it."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    signed = candidate_normal[0] * (xs - cx) + candidate_normal[1] * (ys - cy) - candidate_offset
    keep = np.abs(signed) <= corridor_px
    if int(keep.sum()) < 16:
        return None
    return _pca_line(xs[keep], ys[keep])


def _components_from_mask(mask, min_px, max_components, min_elongation=1.0):
    """Measure every substantial, sufficiently elongated connected component."""
    labeled, count = ndi.label(mask)
    if count == 0:
        return []
    sizes = np.bincount(labeled.ravel(), minlength=count + 1)
    order = [int(index) for index in np.argsort(sizes[1:])[::-1] + 1 if sizes[index] >= min_px]
    measured = []
    for index in order[:max_components]:
        ys, xs = np.nonzero(labeled == index)
        candidate = _pca_line(xs, ys)
        if candidate["elongation"] >= min_elongation:
            measured.append(candidate)
    return measured


def _bright_components(data_sub, threshold_sig, min_px, min_elongation, max_components):
    """Propose bright elongated components above a fixed sky-relative threshold.

    This is the proposer that actually finds real MegaCam trails.  The Hough
    prescreen and the production pipeline both rank detector artefacts above the
    satellite trail in the 2008/2017 fields measured here, while a bright trail
    is simply the brightest elongated connected component in the chip.  Kept
    deliberately outside ``weightmask`` so the proposer is not the code the
    fixture is used to score, and thresholded high (default 20 sigma) so it stays
    a high-precision miner rather than a second detector.
    """
    finite = np.asarray(data_sub)[np.isfinite(data_sub)]
    if finite.size == 0:
        return []
    median = float(np.median(finite))
    sigma = _mad_std(data_sub) or 1.0
    proposal = np.isfinite(data_sub) & (data_sub > median + threshold_sig * sigma)
    return _components_from_mask(proposal, min_px, max_components, min_elongation)


def _column_and_row_noise(data_sub):
    """Robust per-column and per-row noise, for the axis veto."""
    data_sub = np.asarray(data_sub)
    finite = np.isfinite(data_sub)
    safe = np.where(finite, data_sub, np.nan)
    valid_columns = np.any(finite, axis=0)
    valid_rows = np.any(finite, axis=1)
    column_center = np.full(data_sub.shape[1], np.nan, dtype=np.float64)
    row_center = np.full(data_sub.shape[0], np.nan, dtype=np.float64)
    if np.any(valid_columns):
        column_center[valid_columns] = np.nanmedian(safe[:, valid_columns], axis=0)
    if np.any(valid_rows):
        row_center[valid_rows] = np.nanmedian(safe[valid_rows, :], axis=1)
    column = data_sub - column_center[np.newaxis, :]
    row = data_sub - row_center[:, np.newaxis]
    column_abs = np.where(finite, np.abs(column), np.nan)
    row_abs = np.where(finite, np.abs(row), np.nan)
    column_sigma = np.full(data_sub.shape[1], np.inf, dtype=np.float64)
    row_sigma = np.full(data_sub.shape[0], np.inf, dtype=np.float64)
    if np.any(valid_columns):
        column_sigma[valid_columns] = 1.4826 * np.nanmedian(column_abs[:, valid_columns], axis=0)
    if np.any(valid_rows):
        row_sigma[valid_rows] = 1.4826 * np.nanmedian(row_abs[valid_rows, :], axis=1)
    return column_sigma, row_sigma


def _axis_noise_baseline(axis_sigma):
    values = np.asarray(axis_sigma, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else 1.0


def _dedupe_candidates(candidates, tol_px, tol_deg):
    """Drop candidates that repeat an earlier one's CCD-local line."""
    kept = []
    for candidate in candidates:
        duplicate = False
        for existing in kept:
            if angle_between(candidate["normal"], existing["normal"]) > tol_deg:
                continue
            if abs(candidate["measured_offset"] - existing["measured_offset"]) > tol_px:
                continue
            duplicate = True
            break
        if not duplicate:
            kept.append(candidate)
    return kept


def mine_hdu(job):
    """Mine one (exposure, HDU): returns a serialisable candidate record."""
    path, hdu, config_text, corridor_px, quiet, proposers, component_params = job
    (
        min_component_px,
        max_components,
        bright_threshold_sig,
        bright_min_px,
        bright_min_elongation,
    ) = component_params
    sink = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    with sink:
        config = yaml.safe_load(config_text)
        streak_cfg = dict(config["streak_masking"])
        streak_cfg["enable"] = True
        with fitsio.FITS(path) as handle:
            science = np.ascontiguousarray(handle[hdu].read().astype(np.float32))
            header = handle[hdu].read_header()

        record = {
            "hdu": int(hdu),
            "shape": [int(science.shape[0]), int(science.shape[1])],
            "ccdname": str(header.get("CCDNAME", "") or ""),
            "extver": int(header.get("EXTVER", -1)),
            "saturate": float(header.get("SATURATE", 0.0) or 0.0),
            "candidates": [],
            "wcs": None,
        }
        geom = geometry_from_header(header)
        if geom is not None:
            # ZNAXIS* hold the true uncompressed geometry of tiled-compressed HDUs.
            geom["shape"] = [
                int(header.get("ZNAXIS1", science.shape[1])),
                int(header.get("ZNAXIS2", science.shape[0])),
            ]
            record["wcs"] = geom

        existing = np.zeros(science.shape, dtype=bool)
        sky, rms = estimate_background(science, existing, config["sep_background"])
        data_sub = science - sky
        column_sigma, row_sigma = _column_and_row_noise(data_sub)

        candidates = []
        if "houghpeaks" in proposers:
            mask, accepted, _ = detect_streaks_houghpeaks(data_sub, rms, existing, streak_cfg)
            cx, cy = 0.5 * (science.shape[1] - 1), 0.5 * (science.shape[0] - 1)
            for candidate in accepted:
                theta = math.radians(float(candidate["theta_deg"]))
                rho = float(candidate["rho"])
                measured = _measure_candidate(mask, (math.cos(theta), math.sin(theta)), rho, cx, cy, corridor_px)
                if measured is None:
                    continue
                measured["proposed_by"] = ["houghpeaks"]
                measured["detector"] = {
                    "theta_deg": float(candidate["theta_deg"]),
                    "rho": rho,
                    "confidence": float(candidate.get("confidence", float("nan"))),
                }
                candidates.append(measured)
        if "pipeline" in proposers:
            pipeline_mask = detect_streaks(data_sub, rms, existing, streak_cfg)
            for measured in _components_from_mask(pipeline_mask, min_component_px, max_components):
                measured["proposed_by"] = ["pipeline"]
                measured["detector"] = {}
                candidates.append(measured)
        if "bright" in proposers:
            for measured in _bright_components(
                data_sub, bright_threshold_sig, bright_min_px, bright_min_elongation, max_components
            ):
                measured["proposed_by"] = ["bright"]
                measured["detector"] = {}
                candidates.append(measured)
        # The "radon" proposer is gone with the rescue it read candidates from.
        # It proposed lines only for the curation corpus, and on 83 real amps the
        # rescue it depended on accepted on 3 -- all false positives -- while
        # changing injected-trail recall by +0.000 in 8 of 8 cells. Any candidate
        # worth curating that neither `bright` nor `houghpeaks` proposes is a
        # detector problem, not a curation-coverage problem, and the honest way
        # to surface one is `pipeline` (the real production detector).

    if not candidates:
        return record

    h, w = science.shape
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    for candidate in candidates:
        candidate["measured_offset"] = float(
            candidate["normal"][0] * (candidate["point"][0] - cx)
            + candidate["normal"][1] * (candidate["point"][1] - cy)
        )

    candidates = _dedupe_candidates(candidates, tol_px=6.0, tol_deg=1.5)

    median_column = _axis_noise_baseline(column_sigma)
    median_row = _axis_noise_baseline(row_sigma)
    for candidate in candidates:
        candidate["independent"] = _independent_line_stats(
            data_sub, candidate["point"], candidate["direction"], science.shape
        )
        vertical_align = angle_between(candidate["normal"], (1.0, 0.0))
        horizontal_align = angle_between(candidate["normal"], (0.0, 1.0))
        candidate["axis_alignment_deg"] = float(min(vertical_align, horizontal_align))
        veto = None
        if vertical_align <= 1.5:
            x = int(round(candidate["point"][0]))
            if 0 <= x < w and not np.isfinite(column_sigma[x]):
                veto = {
                    "kind": "invalid_column",
                    "coord": x,
                    "axis_sigma": None,
                    "median_axis_sigma": median_column,
                }
            elif 0 <= x < w and column_sigma[x] > 3.0 * median_column:
                veto = {
                    "kind": "bad_column",
                    "coord": x,
                    "axis_sigma": float(column_sigma[x]),
                    "median_axis_sigma": median_column,
                }
        elif horizontal_align <= 1.5:
            y = int(round(candidate["point"][1]))
            if 0 <= y < h and not np.isfinite(row_sigma[y]):
                veto = {
                    "kind": "invalid_row",
                    "coord": y,
                    "axis_sigma": None,
                    "median_axis_sigma": median_row,
                }
            elif 0 <= y < h and row_sigma[y] > 3.0 * median_row:
                veto = {
                    "kind": "bad_row",
                    "coord": y,
                    "axis_sigma": float(row_sigma[y]),
                    "median_axis_sigma": median_row,
                }
        candidate["axis_veto"] = veto
        if geom is not None:
            mosaic = line_to_mosaic(candidate["point"], candidate["direction"], geom)
            if mosaic is not None:
                mosaic["offset_px"] = mosaic["offset_deg"] / DEG_PER_MOSAIC_PX
                clipped = clip_line_to_shape(candidate["point"], candidate["direction"], science.shape)
                if clipped is not None:
                    normal = np.asarray(mosaic["normal"], dtype=np.float64)
                    along = np.array([normal[1], -normal[0]])
                    projected = ccd_to_mosaic(list(clipped), geom) @ along / DEG_PER_MOSAIC_PX
                    mosaic["t_range_px"] = [float(projected.min()), float(projected.max())]
                candidate["mosaic"] = mosaic
        record["candidates"].append(candidate)
    return record
