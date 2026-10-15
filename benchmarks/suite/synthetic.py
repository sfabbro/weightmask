from types import SimpleNamespace

import numpy as np
from scipy.ndimage import binary_dilation

from benchmarks.simulate import GENERATOR_REVISION, METRIC_REVISION, run_masking_test
from benchmarks.suite.scoring import OUTPUT_ROOT, load_config, mask_stats, radon_baseline, simple_hough_baseline
from weightmask.bad import detect_bad_pixels

_SYNTHETIC_CASE_GATES = {
    "synthetic_sparse": {
        "centerline_coverage_min": 0.35,
        "along_trail_coverage_min": 0.35,
        "false_positive_per_mpix_max": 1000.0,
        "overmask_pixels_per_truth_max": 0.25,
        "object_recall_min": 0.90,
        "bad_pixel_f1_min": 0.50,
    }
}


def _streak_geometry_stats(pred_mask, components, centerlines):
    components = np.asarray(components)
    centerlines = np.asarray(centerlines)
    tolerant = binary_dilation(pred_mask, iterations=2)
    centerline_coverages = []
    along_coverages = []
    for label in np.unique(components):
        if label <= 0:
            continue
        coords = np.argwhere(centerlines == label)
        if coords.size == 0:
            continue
        centerline = centerlines == label
        centerline_coverages.append(float(np.mean(pred_mask[centerline])))
        if len(coords) < 2:
            along_coverages.append(float(np.any(tolerant[centerline])))
            continue
        centered = coords - np.mean(coords, axis=0)
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
        positions = centered @ vectors[0]
        hits = tolerant[coords[:, 0], coords[:, 1]]
        if not np.any(hits):
            along_coverages.append(0.0)
        else:
            span = float(np.max(positions) - np.min(positions))
            along_coverages.append(float((np.max(positions[hits]) - np.min(positions[hits])) / max(span, 1.0)))
    return {
        "centerline_coverage": float(np.mean(centerline_coverages)) if centerline_coverages else 0.0,
        "along_trail_coverage": float(np.mean(along_coverages)) if along_coverages else 0.0,
    }


def _synthetic_case_gate_failures(case_name, result):
    gates = _SYNTHETIC_CASE_GATES.get(case_name)
    if gates is None:
        return []
    failures = []
    streak = result.get("streak_stats", {})
    object_metrics = result.get("weightmask", {}).get("Objects", (np.nan, np.nan))
    bad_pixels = result.get("bad_pixel_stats", {})
    values = {
        "centerline coverage": streak.get("centerline_coverage"),
        "along-trail coverage": streak.get("along_trail_coverage"),
        "false positives per Mpix": streak.get("false_positive_per_mpix"),
        "overmask pixels per truth": streak.get("overmask_pixels_per_truth"),
        "object recall": object_metrics[1] if len(object_metrics) > 1 else np.nan,
        "bad-pixel F1": bad_pixels.get("f1"),
    }

    def finite(value):
        try:
            return bool(np.isfinite(float(value)))
        except (TypeError, ValueError):
            return False

    failures.extend(f"{case_name}: {name} is nonfinite" for name, value in values.items() if not finite(value))
    limits = (
        ("centerline coverage", "centerline_coverage_min", lambda value, limit: value < limit, "<"),
        ("along-trail coverage", "along_trail_coverage_min", lambda value, limit: value < limit, "<"),
        ("false positives per Mpix", "false_positive_per_mpix_max", lambda value, limit: value > limit, ">"),
        ("overmask pixels per truth", "overmask_pixels_per_truth_max", lambda value, limit: value > limit, ">"),
        ("object recall", "object_recall_min", lambda value, limit: value < limit, "<"),
        ("bad-pixel F1", "bad_pixel_f1_min", lambda value, limit: value < limit, "<"),
    )
    for name, gate_name, failed, relation in limits:
        if gate_name not in gates:
            failures.append(f"{case_name}: missing gate {gate_name}")
            continue
        value = values[name]
        limit = gates[gate_name]
        if finite(value) and failed(float(value), limit):
            failures.append(f"{case_name}: {name} {float(value):.3f} {relation} {limit:.3f}")
    return failures


def _benchmark_synthetic_bad_pixels(seed, size):
    rng = np.random.default_rng(seed)
    flat = np.ones((size, size), dtype=np.float32)
    truth = np.zeros((size, size), dtype=bool)
    hot_coords = rng.integers(8, size - 8, size=(20, 2))
    for y, x in hot_coords:
        flat[y, x] = 4.0
        truth[y, x] = True
    dead_coords = rng.integers(8, size - 8, size=(15, 2))
    for y, x in dead_coords:
        flat[y, x] = 0.1
        truth[y, x] = True
    bad_col = int(rng.integers(12, size - 12))
    flat[:, bad_col] = 0.05
    truth[:, bad_col] = True

    pred = detect_bad_pixels(
        flat,
        {
            "local_filter_size": 9,
            "local_low_thresh": 0.5,
            "local_high_thresh": 1.8,
            "col_enable": True,
            "col_deriv_sigma": 5.0,
            "col_dead_thresh": 0.1,
        },
        using_unit_flat=False,
    )
    return mask_stats(pred, truth)


def synthetic_v2_cases():
    return [
        {
            "name": "synthetic_sparse",
            "size": 384,
            "noise": 5.0,
            "stars": 20,
            "streak": 50.0,
            "mask_pct": 0.0,
            "regime_type": "normal",
            "seed": 11,
        },
        {
            "name": "synthetic_complex",
            "size": 384,
            "noise": 12.0,
            "stars": 80,
            "streak": 40.0,
            "mask_pct": 0.0,
            "regime_type": "complex",
            "seed": 21,
        },
        {
            "name": "synthetic_gradient_step",
            "size": 384,
            "noise": 12.0,
            "stars": 80,
            "streak": 35.0,
            "mask_pct": 0.0,
            "regime_type": "amplifier_step",
            "seed": 31,
        },
        {
            "name": "synthetic_variable_width",
            "size": 384,
            "noise": 10.0,
            "stars": 60,
            "streak": 45.0,
            "mask_pct": 0.0,
            "regime_type": "variable_width_streak",
            "seed": 41,
        },
        {
            "name": "synthetic_elongated_sources",
            "size": 384,
            "noise": 10.0,
            "stars": 60,
            "streak": 35.0,
            "mask_pct": 0.0,
            "regime_type": "elongated_galaxies",
            "seed": 51,
        },
    ]


def _evaluate_synthetic_case(case, with_baselines=False):
    args = SimpleNamespace(**case)
    metrics, products = run_masking_test(load_config(), args, save_fits=False, return_products=True)
    case_result = {"weightmask": metrics}
    dilated_streak_gt = binary_dilation(products["ground_truth"]["streak"], iterations=2)
    streak_stats = mask_stats(
        products["masks"]["streaks"], products["ground_truth"]["streak"], eval_gt_mask=dilated_streak_gt
    )
    streak_stats.update(
        _streak_geometry_stats(
            products["masks"]["streaks"],
            products["ground_truth"].get("streak_components", np.zeros_like(products["ground_truth"]["streak"])),
            products["ground_truth"].get("streak_centerlines", np.zeros_like(products["ground_truth"]["streak"])),
        )
    )
    case_result["streak_stats"] = streak_stats
    case_result["bad_pixel_stats"] = _benchmark_synthetic_bad_pixels(case["seed"], case["size"])
    if with_baselines:
        data_sub = products["science"] - np.nanmedian(products["science"])
        case_result["baselines"] = {
            "simple_hough": mask_stats(
                simple_hough_baseline(data_sub, products["bkg_rms"]),
                products["ground_truth"]["streak"],
                eval_gt_mask=dilated_streak_gt,
            ),
            "radon": mask_stats(
                radon_baseline(data_sub, products["bkg_rms"]),
                products["ground_truth"]["streak"],
                eval_gt_mask=dilated_streak_gt,
            ),
        }
    return case_result, products


def run_synthetic_v2(with_baselines=False, selected_cases=None):
    out_dir = OUTPUT_ROOT / "synthetic_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for case in synthetic_v2_cases():
        if selected_cases and case["name"] not in selected_cases:
            continue
        case_result, products = _evaluate_synthetic_case(case, with_baselines=with_baselines)
        results[case["name"]] = case_result
        np.savez_compressed(
            out_dir / f"{case['name']}.npz",
            science=products["science"],
            bkg_rms=products["bkg_rms"],
            streak_pred=products["masks"]["streaks"].astype(np.uint8),
            streak_truth=products["ground_truth"]["streak"].astype(np.uint8),
            streak_components=products["ground_truth"].get(
                "streak_components", np.zeros_like(products["ground_truth"]["streak"], dtype=np.int16)
            ),
            streak_centerlines=products["ground_truth"].get(
                "streak_centerlines", np.zeros_like(products["ground_truth"]["streak"], dtype=np.int16)
            ),
        )
    failures = [] if results else ["No benchmark cases were evaluated"]
    for name, result in results.items():
        failures.extend(_synthetic_case_gate_failures(name, result))
        scores = {
            "streak F1": result["streak_stats"]["f1"],
            "object recall": result["weightmask"]["Objects"][1],
            "bad-pixel F1": result["bad_pixel_stats"]["f1"],
        }
        failures.extend(f"{name}: {metric} is nonfinite" for metric, value in scores.items() if not np.isfinite(value))
    if not selected_cases and results:
        streak_f1 = [result["streak_stats"]["f1"] for result in results.values()]
        object_recall = [result["weightmask"]["Objects"][1] for result in results.values()]
        bad_pixel_f1 = [result["bad_pixel_stats"]["f1"] for result in results.values()]
        if float(np.mean(streak_f1)) < 0.20:
            failures.append(f"Synthetic-v2 average streak F1 {float(np.mean(streak_f1)):.3f} < 0.200")
        if float(np.mean(object_recall)) < 0.90:
            failures.append(f"Synthetic-v2 average object recall {float(np.mean(object_recall)):.3f} < 0.900")
        if float(np.mean(bad_pixel_f1)) < 0.50:
            failures.append(f"Synthetic-v2 average bad-pixel F1 {float(np.mean(bad_pixel_f1)):.3f} < 0.500")
    return {
        "suite": "synthetic_v2",
        "generator_revision": GENERATOR_REVISION,
        "metric_revision": METRIC_REVISION,
        "results": results,
        "gate_failures": failures,
    }
