"""Shared configuration, mask scoring and independent streak baselines for the suites."""

from pathlib import Path

import numpy as np
import yaml
from skimage.transform import hough_line, hough_line_peaks

from benchmarks.simulate import _f1
from weightmask.config import default_config_text

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "test_outputs" / "benchmarks"


def load_config():
    return yaml.safe_load(default_config_text())


def mask_stats(pred_mask, gt_mask, eval_gt_mask=None):
    """Compatibility precision/recall statistics for benchmark diagnostics."""
    if eval_gt_mask is None:
        eval_gt_mask = gt_mask
    tp = int(np.sum(pred_mask & eval_gt_mask))
    fp = int(np.sum(pred_mask & (~eval_gt_mask)))
    fn = int(np.sum((~pred_mask) & gt_mask))
    precision = tp / (tp + fp + 1e-9)
    core_hits = int(np.sum(pred_mask & gt_mask))
    recall = core_hits / (core_hits + fn + 1e-9)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(_f1(precision, recall)),
        "pred_area": int(np.sum(pred_mask)),
        "gt_area": int(np.sum(gt_mask)),
        "overmask_fraction": float(fp / (np.sum(pred_mask) + 1e-9)) if np.sum(pred_mask) > 0 else 0.0,
        "false_positive_pixels": fp,
        "false_positive_per_mpix": float(fp / pred_mask.size * 1e6),
        "overmask_pixels_per_truth": float(fp / (np.sum(gt_mask) + 1e-9)),
        "width_ratio": float(np.sum(pred_mask) / (np.sum(gt_mask) + 1e-9)) if np.sum(gt_mask) > 0 else 0.0,
    }


def simple_hough_baseline(data_sub, bkg_rms, thresh_sig=5.0, half_width=3):
    """A plain Hough-transform streak detector, independent of weightmask.

    A comparator is only worth its name if it is a *different* algorithm reached
    through no weightmask code. The two that used to sit here both violated that
    and neither ran: ``simple_hough_baseline`` imported the deleted
    ``_detect_streaks_satdet`` and crashed, and ``_rubin_compatible_kht`` called
    ``detect_streaks`` itself, so a "comparator" was scored against the thing it
    was meant to be compared to. Both are gone.

    What remains is the honest minimal version of the name: threshold, Hough
    transform, keep up to four strongest lines, paint their corridors. No candidate scoring,
    no strip refinement, no vetoes -- the point is to be simple.
    """
    binary = np.isfinite(data_sub) & (data_sub > thresh_sig * bkg_rms)
    if not binary.any():
        return np.zeros_like(data_sub, dtype=bool)
    accumulator, angles, distances = hough_line(binary)
    # hough_line_peaks returns three parallel arrays, not a list of tuples.
    vote, theta, rho = hough_line_peaks(accumulator, angles, distances, min_distance=4, min_angle=4, threshold=40)
    mask = np.zeros_like(data_sub, dtype=bool)
    yy, xx = np.mgrid[0 : data_sub.shape[0], 0 : data_sub.shape[1]]
    for angle, offset in zip(theta[:4], rho[:4]):
        normal = (np.cos(angle), np.sin(angle))
        distance = np.abs(xx * normal[0] + yy * normal[1] - offset)
        mask |= distance <= half_width
    return mask


def radon_baseline(data_sub, bkg_rms, thresh_sig=4.0, theta_step_deg=2.0, min_length=60.0):
    """A standalone Radon line search, independent of weightmask.

    Replaces the ``simple_radon`` comparator the MegaCam manifest asked for and
    the code never provided -- the name sat in ``comparators`` with no
    implementation behind it, so requesting it silently produced no baseline at
    all. This is the matched-filter idea the deleted production rescue used
    (Nir, Zackay & Ofek 2018: a PSF-broadened line template scored along rotated
    axes), written out longhand so the comparison does not route through
    weightmask code.

    For each trial angle the image is projected onto the perpendicular axis. Two
    sinograms are accumulated: the matched-filter sum, and a count of pixels above
    ``thresh_sig``. A line is accepted where the count reaches ``min_length`` and
    the sum peaks along that row. The count is the gate that does the work -- a
    single hot pixel has count 1 and is rejected no matter how bright, which is
    the failure a sum-threshold alone gets wrong.
    """
    finite = np.isfinite(data_sub)
    normalized = np.where(finite, data_sub / np.maximum(bkg_rms, 1e-6), 0.0)
    bright = np.where(finite & (data_sub > thresh_sig * bkg_rms), 1.0, 0.0).astype(np.float32)
    height, width = data_sub.shape
    diagonal = int(np.ceil(np.hypot(height, width))) + 2
    padded_sum = np.zeros((diagonal, diagonal), dtype=np.float32)
    padded_bright = np.zeros((diagonal, diagonal), dtype=np.float32)
    offset_y, offset_x = (diagonal - height) // 2, (diagonal - width) // 2
    padded_sum[offset_y : offset_y + height, offset_x : offset_x + width] = normalized
    padded_bright[offset_y : offset_y + height, offset_x : offset_x + width] = bright
    grid_y, grid_x = np.mgrid[0:diagonal, 0:diagonal]

    mask = np.zeros_like(data_sub, dtype=bool)
    # The image occupies padded rows/cols [offset_y:, offset_x:]. The corridor is
    # measured against those same padded coordinates -- an earlier version used
    # the top-left of the padded grid as if it were the image origin, which shifted
    # every corridor by the pad offset and so found the line at 0/260.
    window_y = grid_y[offset_y : offset_y + height, offset_x : offset_x + width]
    window_x = grid_x[offset_y : offset_y + height, offset_x : offset_x + width]
    for theta_deg in np.arange(0.0, 180.0, theta_step_deg):
        theta = np.deg2rad(theta_deg)
        normal_x, normal_y = np.cos(theta), np.sin(theta)
        # rho is measured on the padded grid, whose x*nx + y*ny range depends on
        # the angle and can go negative. Shift into non-negative bins and keep the
        # offset, so bin i is the geometric offset (i + rho_offset).
        raw = grid_x * normal_x + grid_y * normal_y
        rho_offset = int(np.floor(raw.min())) - 1
        rho = (np.floor(raw) - rho_offset).astype(np.int32)
        n_bins = diagonal * 2 + 4
        projection_sum = np.bincount(rho.ravel(), weights=padded_sum.ravel(), minlength=n_bins)
        support = np.bincount(rho.ravel(), weights=padded_bright.ravel(), minlength=n_bins)

        long_enough = support >= min_length
        if not long_enough.any():
            continue
        candidates = np.flatnonzero(long_enough)
        for index in candidates:
            # Local maximum along rho within its own connected run, so a star
            # cluster at one rho cannot borrow a neighbouring angle's peak.
            if projection_sum[index] < projection_sum[index - 1] or projection_sum[index] < projection_sum[index + 1]:
                continue
            # Bin i is the geometric offset (i + rho_offset); the corridor is
            # drawn around that, in the same padded-grid units the window uses.
            distance = np.abs(window_x * normal_x + window_y * normal_y - (index + rho_offset))
            mask |= distance <= 1.5
    return mask
