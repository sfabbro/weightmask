"""Pin and download the long MegaCam exposures the performance harness times.

Resolves CFHT MegaPrime exposures of at least 500 s through the CADC TAP
service, downloads them under ``benchmark_data/megacam/perf`` and records the
choice in ``test_outputs/perf/exposures.json`` so later runs reuse it.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitsio

from benchmarks.download_data import download_http, quarantine_invalid_file, validate_case_file

ROOT = Path(__file__).resolve().parents[1]
PERF_DATA_DIR = ROOT / "benchmark_data" / "megacam" / "perf"
OUT_DIR = ROOT / "test_outputs" / "perf"
EXPOSURES_JSON = OUT_DIR / "exposures.json"

BASE_WHERE = (
    "Observation.collection = 'CFHT' AND Observation.instrument_name = 'MegaPrime' AND Observation.type = 'OBJECT'"
)
BASE_SELECT = (
    "SELECT TOP {top} Plane.publisherID FROM caom2.Plane AS Plane "
    "JOIN caom2.Observation AS Observation ON Plane.obsID = Observation.obsID "
    "WHERE {where} ORDER BY Plane.publisherID"
)


def safe_id(publisher_id: str) -> str:
    """Map a publisherID (IVO URI or plain CADC id) to a filename-safe id."""
    s = str(publisher_id).strip()
    if "/" in s:
        s = s.split("/")[-1]
    if "?" in s:
        s = s.split("?")[-1]
    return s


def validate_megacam(path: Path) -> tuple[bool, str | None]:
    """Reuse the manifest INSTRUME/DETECTOR check via validate_case_file."""
    return validate_case_file({"expected_instrument": "MegaPrime", "expected_detector": "MegaCam"}, str(path))


def exptime_of_file(path: Path) -> float | None:
    try:
        with fitsio.FITS(str(path)) as hdul:
            # Prefer first 2-D science HDU, fall back to primary.
            for hdu in hdul[1:]:
                try:
                    hdr = hdu.read_header()
                except Exception:
                    continue
                if "EXPTIME" in hdr:
                    try:
                        return float(hdr["EXPTIME"])
                    except (TypeError, ValueError):
                        continue
            try:
                hdr0 = hdul[0].read_header()
                if "EXPTIME" in hdr0:
                    return float(hdr0["EXPTIME"])
            except Exception:
                pass
    except Exception as e:
        print(f"  EXPTIME read failed for {path}: {e}")
        return None
    return None


def _query_candidates(top: int, with_time_filter: bool):
    """Run the manifest-proven CAOM2 query; returns (results_table, used_filter)."""
    # astroquery is not among pod_run.REQUIRED_IMPORTS, and perf_megacam imports this module in pods.
    from astroquery.cadc import Cadc

    cadc = Cadc()
    if with_time_filter:
        # Plan literal first attempt (camelCase). Known to fail with
        # "Column: [timeExposure] not found in TapSchema"; caller falls back.
        where = BASE_WHERE + " AND Plane.timeExposure > 500"
    else:
        where = BASE_WHERE
    query = BASE_SELECT.format(top=top, where=where)
    results = cadc.exec_sync(query)
    return cadc, results


def _resolve_with_server_prefilter(top: int):
    """Efficient candidate query using the real TAP column Plane.time_exposure.

    The plan's ``Plane.timeExposure`` predicate is invalid (TAP error
    "Column: [timeExposure] not found in TapSchema"); the schema column is
    ``time_exposure`` (verified via TAP_SCHEMA.columns). This keeps the
    plan's server-side prefilter intent while the client-side EXPTIME>=500
    header check remains the binding gate.
    """
    from astroquery.cadc import Cadc

    cadc = Cadc()
    where = BASE_WHERE + " AND Plane.time_exposure > 500"
    query = BASE_SELECT.format(top=top, where=where)
    results = cadc.exec_sync(query)
    return cadc, results


def resolve_exposures(force: bool = False) -> list[dict]:
    """Pin 10 long exposures; write and return the exposures.json records.

    CANFAR jobs pre-stage a job-local exposures.json (1-3 manifest records);
    any non-empty reuse with all files present is honored, not just the
    10-exposure baseline.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PERF_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if EXPOSURES_JSON.exists() and not force:
        try:
            records = json.loads(EXPOSURES_JSON.read_text())
            if isinstance(records, list) and len(records) >= 1:
                ok = True
                for rec in records:
                    fp = ROOT / rec.get("file", "")
                    if not fp.exists():
                        ok = False
                        break
                if ok:
                    print(f"Reusing pinned exposures from {EXPOSURES_JSON}")
                    return records
                print("Pinned exposures incomplete (missing files); re-resolving.")
        except Exception as e:
            print(f"Could not reuse {EXPOSURES_JSON}: {e}; re-resolving.")

    # Step 1 order: first attempt with the plan-literal predicate to confirm
    # the TAP error, then fall back per the contingency.
    cadc = None
    results = None
    try:
        cadc, results = _query_candidates(30, with_time_filter=True)
        print("  Plan-literal Plane.timeExposure query unexpectedly succeeded.")
    except Exception as e:
        print(f"  Plan-literal timeExposure predicate failed as expected: {e}")
        print("  Falling back: server prefilter on Plane.time_exposure > 500")
        print("  (schema-verified column; client EXPTIME>=500 remains the gate).")
        cadc, results = _resolve_with_server_prefilter(30)

    publisher_ids = [str(v) for v in list(results["publisherID"])]
    print(f"  Candidate publisherIDs: {len(publisher_ids)}")

    # Prefer calibrated 'p' products; dedupe by observation (numeric prefix)
    # so o/p pairs of one observation count once. Keep publisherID order.
    seen_obs: set[str] = set()
    ordered: list[str] = []
    deferred_o: list[str] = []
    for pid in publisher_ids:
        safe = safe_id(pid)
        obs = safe[:-1] if safe and safe[-1] in ("o", "p") else safe
        if obs in seen_obs:
            continue
        if safe.endswith("p"):
            ordered.append(pid)
            seen_obs.add(obs)
        else:
            deferred_o.append(pid)
    for pid in deferred_o:
        safe = safe_id(pid)
        obs = safe[:-1] if safe and safe[-1] in ("o", "p") else safe
        if obs not in seen_obs:
            ordered.append(pid)
            seen_obs.add(obs)

    # Resolve data URLs in candidate order (single get_data_urls call).
    url_by_pid: dict[str, str] = {}
    try:
        urls = cadc.get_data_urls(results)
        for pid, url in zip(publisher_ids, urls):
            url_by_pid[pid] = url
    except Exception as e:
        print(f"  get_data_urls failed: {e}")

    kept: list[dict] = []
    tried: set[str] = set(ordered)

    def _try_candidates(cands: list[str]) -> None:
        for pid in cands:
            if len(kept) >= 10:
                break
            safe = safe_id(pid)
            out_path = PERF_DATA_DIR / f"{safe}.fits.fz"
            url = url_by_pid.get(pid)
            if out_path.exists():
                print(f"[{len(kept) + 1}/10] Exists: {safe}")
            else:
                if url is None:
                    # Single-row fallback: query this publisherID for its URL.
                    try:
                        q1 = (
                            "SELECT TOP 1 Plane.publisherID FROM caom2.Plane AS Plane "
                            f"WHERE Plane.publisherID = '{pid}'"
                        )
                        r1 = cadc.exec_sync(q1)
                        u1 = cadc.get_data_urls(r1)
                        url = u1[0] if u1 else None
                    except Exception as e:
                        print(f"  URL resolve failed for {pid}: {e}")
                        continue
                # Proven direct-pub path for calibrated 'p' products (download_cadc).
                candidates = []
                if safe.endswith("p"):
                    candidates.append(f"https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/{safe}.fits.fz")
                if url is not None:
                    candidates.append(url)
                ok = False
                out_path.parent.mkdir(parents=True, exist_ok=True)
                for cand in candidates:
                    if download_http(cand, out_path):
                        ok = True
                        break
                if not ok:
                    continue
            valid, reason = validate_megacam(out_path)
            if not valid:
                print(f"  Validation failed for {safe}: {reason}")
                quarantine_invalid_file(out_path)
                continue
            exptime = exptime_of_file(out_path)
            print(f"  {safe}: EXPTIME={exptime}")
            if exptime is None or exptime < 500:
                print(f"  Skipping {safe}: EXPTIME {exptime} < 500 s.")
                continue
            try:
                size = out_path.stat().st_size
            except OSError:
                size = 0
            kept.append(
                {
                    "publisherID": pid,
                    "safe_id": safe,
                    "file": str(out_path.relative_to(ROOT)),
                    "exptime": float(exptime),
                    "size_bytes": int(size),
                }
            )
            print(f"  Kept [{len(kept)}/10]: {safe} ({exptime:.1f}s)")

    _try_candidates(ordered)
    if len(kept) < 10:
        print(f"Only {len(kept)}/10 after TOP-30; extending to TOP-100.")
        _, results100 = _resolve_with_server_prefilter(100)
        pids100 = [str(v) for v in list(results100["publisherID"])]
        try:
            urls100 = cadc.get_data_urls(results100)
            for pid, url in zip(pids100, urls100):
                url_by_pid.setdefault(pid, url)
        except Exception as e:
            print(f"  get_data_urls(TOP-100) failed: {e}")
        extra: list[str] = []
        seen2 = set(tried)
        # Rebuild order preference for the TOP-100 list.
        for pid in pids100:
            if pid in seen2:
                continue
            safe = safe_id(pid)
            obs = safe[:-1] if safe and safe[-1] in ("o", "p") else safe
            if safe.endswith("p") and obs not in {k["safe_id"][:-1] for k in kept}:
                extra.append(pid)
                seen2.add(pid)
        for pid in pids100:
            if pid in seen2:
                continue
            safe = safe_id(pid)
            if safe.endswith("p"):
                extra.append(pid)
                seen2.add(pid)
        for pid in pids100:
            if pid in seen2:
                continue
            extra.append(pid)
        _try_candidates(extra)

    if len(kept) < 10:
        raise SystemExit(f"Could only pin {len(kept)}/10 long exposures; aborting.")
    kept = kept[:10]
    EXPOSURES_JSON.write_text(json.dumps(kept, indent=2) + "\n")
    print(f"Wrote {EXPOSURES_JSON} with {len(kept)} exposures.")
    return kept
