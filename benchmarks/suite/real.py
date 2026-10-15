import hashlib

import fitsio
import numpy as np

from benchmarks.download_data import validate_case_file
from benchmarks.simulate import METRIC_REVISION
from benchmarks.suite.scoring import (
    OUTPUT_ROOT,
    ROOT,
    load_config,
    mask_stats,
    radon_baseline,
    simple_hough_baseline,
)
from weightmask.bad import detect_dark_hot_pixels
from weightmask.contract import (
    INVERSE_VARIANCE_SEMANTICS,
    MASK_POLARITY,
    QualityBit,
    build_weight_product,
    valid_inverse_variance,
)
from weightmask.cosmics import detect_cosmic_rays
from weightmask.streaks import detect_streaks
from weightmask.variance import calculate_inverse_variance


def run_manifest_suite(manifest, with_baselines=False, selected_cases=None):
    suite_results = {}
    failures = []
    for case in manifest["cases"]:
        if selected_cases and case["case_id"] not in selected_cases:
            continue
        print(f"[{manifest['suite']}] evaluating {case['case_id']} ...")
        case_path = ROOT / case["local_path"]
        result = {
            "case_id": case["case_id"],
            "source_identifier": case["source_identifier"],
            "status": "missing_data",
            "download_url": case.get("download_url"),
        }
        if not case_path.exists():
            failures.append(f"{case['case_id']}: required science data is unavailable at {case['local_path']}")
            suite_results[case["case_id"]] = result
            continue

        if case["label_recipe"] == "dark_injection_v1":
            dark_path = ROOT / case.get("dark_local_path", "")
            if not dark_path.exists():
                result["validation_error"] = f"required dark residual is unavailable at {case.get('dark_local_path')}"
                failures.append(f"{case['case_id']}: {result['validation_error']}")
                suite_results[case["case_id"]] = result
                continue

        valid, reason = validate_case_file(case, case_path)
        if not valid:
            result["status"] = "invalid_instrument"
            result["validation_error"] = reason
            failures.append(f"{case['case_id']}: {reason}")
            suite_results[case["case_id"]] = result
            continue

        science_sha256 = None
        if case["label_recipe"] == "manual_streak_mask":
            science_sha256, provenance_error = _validate_science_pin(case, case_path)
            if science_sha256 is not None:
                result["science_sha256"] = science_sha256
            if provenance_error:
                result["status"] = "invalid_science_provenance"
                result["validation_error"] = provenance_error
                failures.append(f"{case['case_id']}: {provenance_error}")
                suite_results[case["case_id"]] = result
                continue

        data, hdr = _load_case_image(case_path)
        if data is None:
            result["status"] = "load_failed"
            failures.append(f"{case['case_id']}: science image could not be loaded")
            suite_results[case["case_id"]] = result
            continue
        science_shape = data.shape
        data, crop = _select_case_cutout(case, data)

        truth_mask = None
        label_evidence = None
        if case["label_recipe"] == "manual_streak_mask":
            truth_mask, label_evidence, label_status, label_error = _load_case_label(case, science_shape, crop)
            if label_error:
                result["status"] = label_status
                result["validation_error"] = label_error
                failures.append(f"{case['case_id']}: {label_error}")
                suite_results[case["case_id"]] = result
                continue

        reference_inverse_variance, native_quality_mask, reference_error = _load_quality_reference(
            case, case_path, hdr, crop
        )
        if reference_error:
            result["status"] = "invalid_quality_reference"
            result["validation_error"] = reference_error
            failures.append(f"{case['case_id']}: {reference_error}")
            suite_results[case["case_id"]] = result
            continue

        result["status"] = "loaded"
        result["shape"] = list(data.shape)
        result["crop"] = crop
        result["instrument"] = hdr.get("INSTRUME") or hdr.get("DETECTOR")
        result["extname"] = hdr.get("EXTNAME")
        result["exptime"] = hdr.get("EXPTIME")
        if science_sha256 is not None:
            result["label_artifact"] = label_evidence
        metrics = _evaluate_real_case(
            case,
            data,
            hdr,
            with_baselines=with_baselines,
            truth_mask=truth_mask,
            reference_inverse_variance=reference_inverse_variance,
            native_quality_mask=native_quality_mask,
        )
        result.update(metrics)
        quality_metrics = metrics.get("quality_validation")
        if quality_metrics is not None:
            failures.extend(_quality_gate_failures(case["case_id"], quality_metrics, manifest.get("quality_gates", {})))
        suite_results[case["case_id"]] = result
    if not suite_results:
        failures.append("No benchmark cases were evaluated")
    return {
        "suite": manifest["suite"],
        "metric_revision": METRIC_REVISION,
        "results": suite_results,
        "gate_failures": failures,
    }


def _load_case_image(case_path):
    """Load the largest likely science image from a FITS file."""
    best = None
    hdr_best = None
    best_idx = None
    with fitsio.FITS(case_path) as hdul:
        for idx, hdu in enumerate(hdul):
            try:
                hdr = hdu.read_header()
                naxis = int(hdr.get("NAXIS", 0))
            except Exception:
                continue
            if naxis != 2:
                continue
            extname = str(hdr.get("EXTNAME", "")).upper()
            if extname in {"ERR", "DQ"}:
                continue
            naxis1 = int(hdr.get("NAXIS1", 0))
            naxis2 = int(hdr.get("NAXIS2", 0))
            if naxis1 <= 0 or naxis2 <= 0:
                continue
            score = int(naxis1 * naxis2)
            if best is None or score > best[0]:
                best = (score, (naxis2, naxis1))
                hdr_best = hdr
                best_idx = idx
    if best is None:
        return None, None
    with fitsio.FITS(case_path) as hdul:
        return hdul[best_idx].read().astype(np.float32), hdr_best


def _iter_windows(shape, window_shape, stride):
    h, w = shape
    wh, ww = window_shape
    ys = list(range(0, max(h - wh, 0) + 1, stride))
    xs = list(range(0, max(w - ww, 0) + 1, stride))
    if not ys or ys[-1] != max(h - wh, 0):
        ys.append(max(h - wh, 0))
    if not xs or xs[-1] != max(w - ww, 0):
        xs.append(max(w - ww, 0))
    for y0 in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            yield y0, x0, y0 + wh, x0 + ww


def _stable_seed(text):
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**32)


def _center_crop(data, crop_shape):
    h, w = data.shape
    ch, cw = crop_shape
    ch = min(ch, h)
    cw = min(cw, w)
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return data[y0 : y0 + ch, x0 : x0 + cw], {"y0": y0, "x0": x0, "height": ch, "width": cw}


def _random_crop(data, crop_shape, seed):
    h, w = data.shape
    ch, cw = crop_shape
    ch = min(ch, h)
    cw = min(cw, w)
    rng = np.random.default_rng(seed)
    y0 = 0 if h == ch else int(rng.integers(0, h - ch + 1))
    x0 = 0 if w == cw else int(rng.integers(0, w - cw + 1))
    return data[y0 : y0 + ch, x0 : x0 + cw], {"y0": y0, "x0": x0, "height": ch, "width": cw}


def _select_case_cutout(case, data):
    """Select one deterministic native-resolution cutout for a real-data case."""
    crop_shape = tuple(case.get("crop_shape", [1024, 1024]))
    if data.shape[0] <= crop_shape[0] and data.shape[1] <= crop_shape[1]:
        return data, {"y0": 0, "x0": 0, "height": data.shape[0], "width": data.shape[1]}
    mode = case.get("crop_mode", "random")
    if mode == "center":
        return _center_crop(data, crop_shape)
    seed = int(case.get("cutout_seed", _stable_seed(case["case_id"])))
    return _random_crop(data, crop_shape, seed)


def _crop_reference(array, crop):
    """Apply a science cutout to a same-frame reference plane."""
    array = np.asarray(array)
    expected_shape = (int(crop["height"]), int(crop["width"]))
    if array.ndim != 2:
        raise ValueError(f"reference plane must be 2-D, got shape {array.shape}")
    y0 = int(crop["y0"])
    x0 = int(crop["x0"])
    y1 = y0 + expected_shape[0]
    x1 = x0 + expected_shape[1]
    if y1 > array.shape[0] or x1 > array.shape[1]:
        raise ValueError(f"reference plane shape {array.shape} does not cover science crop {crop}")
    return array[y0:y1, x0:x1]


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label_artifact(case):
    artifact = case.get("label_artifact")
    if not isinstance(artifact, dict):
        return None, "manual label recipe requires a label_artifact mapping"
    required = {"path", "sha256", "science_sha256", "coordinate_frame", "polarity"}
    missing = sorted(required - artifact.keys())
    if missing:
        return None, f"label_artifact is missing required fields: {', '.join(missing)}"
    if artifact["coordinate_frame"] != "science_full_frame":
        return None, "label_artifact coordinate_frame must be science_full_frame"
    if artifact["polarity"] != "one_means_trail":
        return None, "label_artifact polarity must be one_means_trail"
    return artifact, None


def _valid_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _validate_science_pin(case, case_path):
    """Require an exact source-exposure pin before accepting a manual label."""
    artifact, error = _label_artifact(case)
    if error:
        return None, error
    expected = artifact["science_sha256"]
    if not _valid_sha256(expected):
        return None, "label_artifact science_sha256 is not a lowercase SHA-256 digest"
    actual = _sha256_file(case_path)
    if actual != expected:
        return actual, f"science SHA-256 mismatch: expected {expected}, got {actual}"
    return actual, None


def _load_case_label(case, science_shape, crop):
    """Load a provenance-pinned, full-science-frame binary manual label."""
    artifact, error = _label_artifact(case)
    if error:
        return None, None, "invalid_label_provenance", error
    label_path_value = artifact["path"]
    if not isinstance(label_path_value, str) or not label_path_value:
        return None, None, "invalid_label_provenance", "label_artifact path must be a non-empty string"
    label_path = ROOT / label_path_value
    if not label_path.exists():
        return None, None, "missing_labels", f"required label is unavailable at {label_path_value}"
    expected_hash = artifact["sha256"]
    if not _valid_sha256(expected_hash):
        return (
            None,
            None,
            "invalid_label_provenance",
            "label_artifact sha256 is not pinned to a lowercase SHA-256 digest",
        )
    actual_hash = _sha256_file(label_path)
    if actual_hash != expected_hash:
        return (
            None,
            None,
            "invalid_label_provenance",
            f"label SHA-256 mismatch: expected {expected_hash}, got {actual_hash}",
        )
    label, _ = _load_case_image(label_path)
    if label is None:
        return None, None, "invalid_labels", f"could not load required label at {label_path_value}"
    if label.shape != tuple(science_shape):
        return (
            None,
            None,
            "invalid_labels",
            f"full-frame label shape {label.shape} does not match science shape {tuple(science_shape)}",
        )
    if not np.all(np.isfinite(label)) or not np.all((label == 0) | (label == 1)):
        return None, None, "invalid_labels", "manual label must be a finite binary 0/1 mask"
    try:
        label = _crop_reference(label, crop).astype(bool)
    except ValueError as exc:
        return None, None, "invalid_labels", str(exc)
    if not np.any(label):
        return (
            None,
            None,
            "invalid_labels",
            f"required manual label at {label_path_value} contains no flagged pixels in the selected cutout",
        )
    evidence = {
        "path": label_path_value,
        "sha256": actual_hash,
        "science_sha256": artifact["science_sha256"],
        "coordinate_frame": artifact["coordinate_frame"],
        "polarity": artifact["polarity"],
    }
    return label, evidence, None, None


def _load_named_plane(case_path, extname, extver, crop):
    """Load an ERR/DQ plane matching the selected science extension."""
    with fitsio.FITS(case_path) as hdul:
        for hdu in hdul:
            try:
                header = hdu.read_header()
                if str(header.get("EXTNAME", "")).upper() != extname.upper():
                    continue
                if extver is not None and str(header.get("EXTVER")) != str(extver):
                    continue
                return _crop_reference(hdu.read(), crop)
            except (OSError, RuntimeError, TypeError, ValueError):
                continue
    return None


def _load_quality_reference(case, case_path, science_header, crop):
    """Load instrument-provided inverse variance and quality-mask semantics."""
    reference = case.get("quality_reference")
    if reference is None:
        return None, None, None
    if not isinstance(reference, dict):
        return None, None, "quality_reference must be a mapping"

    inverse_variance_name = reference.get("inverse_variance")
    quality_mask_name = reference.get("quality_mask")
    if not inverse_variance_name or not quality_mask_name:
        return None, None, "quality_reference requires inverse_variance and quality_mask planes"

    extver = science_header.get("EXTVER")
    error = _load_named_plane(case_path, inverse_variance_name, extver, crop)
    dq = _load_named_plane(case_path, quality_mask_name, extver, crop)
    if error is None or dq is None:
        return (
            None,
            None,
            (f"missing matching {inverse_variance_name}/{quality_mask_name} planes for science EXTVER={extver}"),
        )

    error = np.asarray(error, dtype=np.float64)
    inverse_variance = np.zeros(error.shape, dtype=np.float32)
    usable = np.isfinite(error) & (error > 0)
    inverse_variance[usable] = (1.0 / np.square(error[usable])).astype(np.float32)
    return inverse_variance, np.asarray(dq) != 0, None


def _robust_sigma(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    q1, q3 = np.percentile(values, (25.0, 75.0))
    return float(0.7413 * (q3 - q1))


def _image_inverse_variance(data, source_mask, header):
    """Run the classical theoretical-plus-rescaling path for flat-fielded data."""
    finite = np.isfinite(data)
    sky_level = float(np.nanmedian(data))
    noise = _robust_sigma(data[finite] - sky_level)
    sky_map = np.full(data.shape, max(sky_level, 0.0), dtype=np.float32)
    flat_map = np.ones(data.shape, dtype=np.float32)
    bkg_rms = np.full(data.shape, max(noise, 1e-6), dtype=np.float32)
    variance_cfg = dict(load_config().get("variance", {}))
    variance_cfg["gain"] = float(header.get("GAIN", variance_cfg.get("default_gain", 1.5)))
    variance_cfg["read_noise"] = float(header.get("RDNOISE", variance_cfg.get("default_rdnoise", 5.0)))
    return calculate_inverse_variance(
        variance_cfg,
        sky_map,
        flat_map,
        bkg_rms,
        sci_data=data,
        obj_mask=source_mask,
    )


def _quality_validation_metrics(data, predicted_mask, truth_mask, inverse_variance, native_quality_mask=None):
    """Measure the W1 quality semantics without changing detector algorithms."""
    data = np.asarray(data)
    predicted_mask = np.asarray(predicted_mask, dtype=bool)
    truth_mask = np.asarray(truth_mask, dtype=bool)
    native_quality_mask = (
        np.zeros(data.shape, dtype=bool) if native_quality_mask is None else np.asarray(native_quality_mask, dtype=bool)
    )
    for name, array in {
        "predicted mask": predicted_mask,
        "truth mask": truth_mask,
        "native quality mask": native_quality_mask,
        "inverse variance": inverse_variance,
    }.items():
        if np.asarray(array).shape != data.shape:
            raise ValueError(f"{name} shape {np.asarray(array).shape} does not match science shape {data.shape}")

    quality_mask = np.zeros(data.shape, dtype=np.uint32)
    quality_mask[native_quality_mask] |= np.uint32(QualityBit.BAD_PIXEL)
    quality_mask[predicted_mask] |= np.uint32(QualityBit.STREAK)
    product = build_weight_product(inverse_variance, quality_mask)

    finite = np.isfinite(data)
    center = float(np.nanmedian(data))
    sigma = _robust_sigma(data[finite] - center)
    source_mask = finite & ((data - center) > 8.0 * sigma) if sigma > 0 else np.zeros(data.shape, dtype=bool)
    reference_flagged = truth_mask | native_quality_mask
    usable_ivar = valid_inverse_variance(inverse_variance)
    background = finite & usable_ivar & ~reference_flagged & ~source_mask
    if sigma > 0:
        background &= np.abs(data - center) < 3.0 * sigma

    overmask_fraction = float(np.mean(predicted_mask[background])) if np.any(background) else None
    positive_flux = np.maximum(data - center, 0.0)
    flux_region = source_mask & ~reference_flagged
    source_flux = float(np.sum(positive_flux[flux_region]))
    flux_bias_fraction = (
        float(np.sum(positive_flux[flux_region & predicted_mask]) / source_flux) if source_flux > 0 else None
    )
    standardized_background = (data[background] - np.median(data[background])) * np.sqrt(
        product.inverse_variance[background]
    )
    noise_scale = _robust_sigma(standardized_background) if standardized_background.size else None

    excluded = native_quality_mask | predicted_mask | ~usable_ivar
    clean = usable_ivar & ~native_quality_mask & ~predicted_mask
    invalid = ~usable_ivar
    return {
        "mask_polarity": product.metadata["quality_mask"].mask_polarity,
        "inverse_variance_semantics": product.metadata["inverse_variance"].semantics,
        "flagged_pixels_have_zero_weight": bool(np.all(product.weight[excluded] == 0)),
        "clean_weight_matches_inverse_variance": bool(
            np.allclose(product.weight[clean], product.inverse_variance[clean])
        ),
        "invalid_variance_is_flagged": bool(
            np.all((product.quality_mask[invalid] & np.uint32(QualityBit.INVALID_VARIANCE)) != 0)
        ),
        "overmask_fraction": overmask_fraction,
        "flux_bias_fraction": flux_bias_fraction,
        "noise_scale": noise_scale,
        "background_pixels": int(np.count_nonzero(background)),
        "source_pixels": int(np.count_nonzero(flux_region)),
    }


def _quality_gate_failures(case_id, metrics, gates):
    failures = []
    if metrics.get("mask_polarity") != MASK_POLARITY:
        failures.append(f"{case_id}: mask_polarity is not {MASK_POLARITY}")
    if metrics.get("inverse_variance_semantics") != INVERSE_VARIANCE_SEMANTICS:
        failures.append(f"{case_id}: inverse_variance_semantics is not {INVERSE_VARIANCE_SEMANTICS}")
    for key in (
        "flagged_pixels_have_zero_weight",
        "clean_weight_matches_inverse_variance",
        "invalid_variance_is_flagged",
    ):
        if not metrics.get(key):
            failures.append(f"{case_id}: {key} is false")

    limits = (
        ("overmask_fraction", "max_overmask_fraction", lambda value, limit: value > limit, ">"),
        ("flux_bias_fraction", "max_flux_bias_fraction", lambda value, limit: value > limit, ">"),
        ("noise_scale", "noise_scale_min", lambda value, limit: value < limit, "<"),
        ("noise_scale", "noise_scale_max", lambda value, limit: value > limit, ">"),
    )
    for metric_name, gate_name, failed, relation in limits:
        value = metrics.get(metric_name)
        limit = gates.get(gate_name)
        if value is None or not np.isfinite(value):
            failures.append(f"{case_id}: {metric_name} is unavailable or nonfinite")
        elif limit is not None and failed(value, limit):
            failures.append(f"{case_id}: {metric_name} {value:.6f} {relation} {limit:.6f}")
    return failures


def _write_debug_mask(case_id, suite_name, **arrays):
    out_dir = OUTPUT_ROOT / suite_name / case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "debug_masks.npz", **arrays)


def _match_dark_to_science(dark, science_shape, seed):
    """Select one deterministic native-resolution dark cutout matching the science cutout."""
    crop, _ = _random_crop(dark, science_shape, seed)
    return crop


def _evaluate_blank_control(data, bkg_rms, with_baselines):
    streak_cfg = load_config()["streak_masking"]
    streak_mask = detect_streaks(
        data - np.nanmedian(data),
        bkg_rms,
        np.zeros_like(data, dtype=bool),
        {**streak_cfg, "enable": True, "mode": "auto_ground", "debug": True, "enable_sparse_ransac": True},
    )
    metrics = {
        "weightmask": {
            "streak_area_fraction": float(np.mean(streak_mask)),
            "streak_pixels": int(np.sum(streak_mask)),
        }
    }
    baselines = {}
    if with_baselines:
        baselines["simple_hough"] = {
            "streak_pixels": int(np.sum(simple_hough_baseline(data - np.nanmedian(data), bkg_rms)))
        }
        baselines["radon"] = {"streak_pixels": int(np.sum(radon_baseline(data - np.nanmedian(data), bkg_rms)))}
    return metrics, streak_mask, baselines


def _evaluate_dark_injection(case, data, hdr, with_baselines):
    dark_path = ROOT / case.get("dark_local_path", "")
    if not dark_path.exists():
        return (
            {"weightmask": {"status": "missing_dark_residual"}},
            {
                "pred_bad": np.zeros_like(data, dtype=bool),
                "pred_cr": np.zeros_like(data, dtype=bool),
                "truth": np.zeros_like(data, dtype=bool),
            },
            {},
        )

    dark, _ = _load_case_image(dark_path)
    if dark is None:
        return (
            {"weightmask": {"status": "load_failed_dark_residual"}},
            {
                "pred_bad": np.zeros_like(data, dtype=bool),
                "pred_cr": np.zeros_like(data, dtype=bool),
                "truth": np.zeros_like(data, dtype=bool),
            },
            {},
        )

    science = data.astype(np.float32)
    dark = _match_dark_to_science(dark.astype(np.float32), science.shape, _stable_seed(case["case_id"] + "_dark"))
    injected = science + dark
    finite_dark = dark[np.isfinite(dark)]
    if finite_dark.size == 0:
        truth = np.zeros_like(dark, dtype=bool)
    else:
        truth = dark > np.percentile(finite_dark, 99.5)

    pred_bad = detect_dark_hot_pixels(dark, load_config().get("dark_masking", {}))
    existing = np.zeros_like(injected, dtype=bool)
    pred_cr = detect_cosmic_rays(
        injected,
        existing,
        float(hdr.get("SATURATE", 65535.0)),
        float(hdr.get("GAIN", 1.5)),
        float(hdr.get("RDNOISE", 5.0)),
        {"sigclip": 5.0, "objlim": 5.0, "dynamic_objlim": True, "psf_aware": True, "dilate_cr": False},
        bkg_rms_map=np.full_like(injected, np.nanstd(injected - np.nanmedian(injected)) + 1e-3),
    )
    metrics = {
        "weightmask": {
            "bad_pixels": mask_stats(pred_bad, truth),
            "cosmics": mask_stats(pred_cr, truth),
        }
    }
    baselines = {}
    # ponytail: no independent dark comparator is installed. Truth scored
    # against itself and the postfiltered CR result are not valid baselines.
    return metrics, {"pred_bad": pred_bad, "pred_cr": pred_cr, "truth": truth}, baselines


def _evaluate_streak_case(
    case,
    data,
    hdr,
    with_baselines,
    truth_mask,
    reference_inverse_variance,
    native_quality_mask,
):
    bkg_rms = np.full_like(data, np.nanstd(data - np.nanmedian(data)) + 1e-3)
    data_sub = data - np.nanmedian(data)
    streak_cfg = load_config()["streak_masking"]
    weightmask_mask = detect_streaks(
        data_sub,
        bkg_rms,
        np.zeros_like(data, dtype=bool),
        {**streak_cfg, "enable": True, "mode": "auto_ground", "debug": True, "enable_sparse_ransac": True},
    )
    metrics = {
        "weightmask": {
            "streak_pixels": int(np.sum(weightmask_mask)),
            "streak_area_fraction": float(np.mean(weightmask_mask)),
        }
    }
    if truth_mask is None:
        raise ValueError(f"{case['case_id']} requires a manual streak label")
    if reference_inverse_variance is None:
        sigma = _robust_sigma(data_sub)
        source_mask = np.isfinite(data_sub) & (data_sub > 8.0 * sigma) if sigma > 0 else np.zeros_like(data, bool)
        reference_inverse_variance = _image_inverse_variance(data, source_mask, hdr)
        reference_name = "classical_theoretical_rescaled"
    else:
        reference_name = "instrument_err_dq"
    if reference_inverse_variance is None:
        raise ValueError(f"{case['case_id']} could not produce inverse variance")
    metrics["quality_validation"] = _quality_validation_metrics(
        data,
        weightmask_mask,
        truth_mask,
        reference_inverse_variance,
        native_quality_mask=native_quality_mask,
    )
    metrics["quality_validation"]["reference"] = reference_name
    baselines = {}
    if with_baselines:
        if "simple_hough" in case.get("comparators", []):
            hough_mask = simple_hough_baseline(data_sub, bkg_rms)
            baselines["simple_hough"] = {
                "streak_pixels": int(np.sum(hough_mask)),
                "overlap_with_weightmask": int(np.sum(hough_mask & weightmask_mask)),
            }
        if "radon" in case.get("comparators", []):
            radon_mask = radon_baseline(data_sub, bkg_rms)
            baselines["radon"] = {
                "streak_pixels": int(np.sum(radon_mask)),
                "overlap_with_weightmask": int(np.sum(radon_mask & weightmask_mask)),
            }
        # A requested comparator with no implementation must be reported as not
        # run, not dropped. ``simple_radon`` sat in the MegaCam manifest with no
        # code behind it, so asking for it silently produced no baseline and the
        # summary looked complete. Same for the two acstools comparators, whose
        # old handlers were try/except around a dict literal and so always
        # answered "available" without running anything.
        for wanted in case.get("comparators", []):
            if wanted not in baselines:
                baselines[wanted] = {"status": "not_implemented", "reason": "no comparator code in this repository"}
    return metrics, weightmask_mask, baselines


def _evaluate_real_case(
    case,
    data,
    hdr,
    with_baselines=False,
    truth_mask=None,
    reference_inverse_variance=None,
    native_quality_mask=None,
):
    suite_name = "megacam_real" if "megacam" in case["case_id"] else "acs_compare"
    if case["label_recipe"] == "blank_control":
        bkg_rms = np.full_like(data, np.nanstd(data - np.nanmedian(data)) + 1e-3)
        metrics, streak_mask, baselines = _evaluate_blank_control(data, bkg_rms, with_baselines)
        _write_debug_mask(
            case["case_id"], suite_name, science=data.astype(np.float32), streak_pred=streak_mask.astype(np.uint8)
        )
        metrics["baselines"] = baselines
        return metrics
    if case["label_recipe"] == "dark_injection_v1":
        metrics, arrays, baselines = _evaluate_dark_injection(case, data, hdr, with_baselines)
        _write_debug_mask(
            case["case_id"],
            suite_name,
            science=data.astype(np.float32),
            **{k: v.astype(np.uint8) if v.dtype == bool else v for k, v in arrays.items()},
        )
        metrics["baselines"] = baselines
        return metrics

    metrics, streak_mask, baselines = _evaluate_streak_case(
        case,
        data,
        hdr,
        with_baselines,
        truth_mask,
        reference_inverse_variance,
        native_quality_mask,
    )
    _write_debug_mask(
        case["case_id"],
        suite_name,
        science=data.astype(np.float32),
        streak_pred=streak_mask.astype(np.uint8),
        streak_truth=truth_mask.astype(np.uint8),
    )
    metrics["baselines"] = baselines
    return metrics
