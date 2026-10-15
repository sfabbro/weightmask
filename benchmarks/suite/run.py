"""Run the WeightMask benchmark suites: ``pixi run benchmark-{synthetic,megacam,acs}``."""

import argparse
import json

from benchmarks.download_data import load_manifest, process_suite
from benchmarks.suite.real import run_manifest_suite
from benchmarks.suite.scoring import OUTPUT_ROOT
from benchmarks.suite.synthetic import run_synthetic_v2, synthetic_v2_cases


def _write_suite_outputs(summary):
    out_dir = OUTPUT_ROOT / summary["suite"]
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metrics.json"
    md_path = out_dir / "summary.md"
    with open(json_path, "w") as handle:
        json.dump(summary, handle, indent=2)

    lines = [f"# Benchmark Summary: {summary['suite']}", ""]
    if summary.get("gate_failures"):
        lines.extend(["## Gate Failures", ""])
        lines.extend([f"- {item}" for item in summary["gate_failures"]])
        lines.append("")
    lines.extend(["## Results", ""])
    for name, result in summary["results"].items():
        status = result.get("status", "ok")
        lines.append(f"- `{name}`: {status}")
    with open(md_path, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return json_path, md_path


def run_suite(suite, with_baselines=False, selected_cases=None, download=False):
    if selected_cases:
        suites = ("synthetic_v2", "megacam_real", "acs_compare") if suite == "all" else (suite,)
        known = {
            name: {case["name"] for case in synthetic_v2_cases()}
            if name == "synthetic_v2"
            else {case["case_id"] for case in load_manifest(name)["cases"]}
            for name in suites
        }
        unknown = selected_cases - set().union(*known.values())
        if unknown:
            return {
                "suite": suite,
                "results": {},
                "gate_failures": [f"Unknown benchmark case(s): {', '.join(sorted(unknown))}"],
            }
    if suite == "synthetic_v2":
        return run_synthetic_v2(with_baselines=with_baselines, selected_cases=selected_cases)
    if suite in {"megacam_real", "acs_compare"}:
        if download:
            process_suite(suite)
        manifest = load_manifest(suite)
        return run_manifest_suite(manifest, with_baselines=with_baselines, selected_cases=selected_cases)
    if suite == "all":
        combined = {}
        failures = []
        for item in ("synthetic_v2", "megacam_real", "acs_compare"):
            if selected_cases and not selected_cases.intersection(known[item]):
                continue
            summary = run_suite(item, with_baselines=with_baselines, selected_cases=selected_cases, download=download)
            combined[item] = summary["results"]
            failures.extend(summary.get("gate_failures", []))
            _write_suite_outputs(summary)
        return {"suite": "all", "results": combined, "gate_failures": failures}
    raise ValueError(f"Unknown suite '{suite}'")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run WeightMask benchmark suites.")
    parser.add_argument("--suite", required=True, choices=["synthetic_v2", "megacam_real", "acs_compare", "all"])
    parser.add_argument("--with-baselines", action="store_true")
    parser.add_argument("--download", action="store_true", help="Attempt to download missing real data")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)

    summary = run_suite(
        args.suite, with_baselines=args.with_baselines, selected_cases=set(args.case) or None, download=args.download
    )
    json_path, md_path = _write_suite_outputs(summary)
    print(f"Wrote benchmark metrics to {json_path}")
    print(f"Wrote benchmark summary to {md_path}")
    if summary.get("gate_failures"):
        print("Benchmark gate failures:")
        for item in summary["gate_failures"]:
            print(f"  - {item}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
