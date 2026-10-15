"""Compare two directories of weightmask products HDU by HDU.

Masks must match exactly; floating-point products are compared within
dtype-aware tolerances, and every HDU must carry its WMART/WMSEM contract.
"""

from __future__ import annotations

from pathlib import Path

import fitsio
import numpy as np

_PRODUCT_TOLERANCE_POLICY = {
    "inverse_variance": {"relative_floor": 2e-6, "absolute_floor": 1e-7, "ulp_factor": 8},
    "normalized_weight": {"relative_floor": 2e-6, "absolute_floor": 1e-6, "ulp_factor": 8},
    "weight": {"relative_floor": 2e-6, "absolute_floor": 1e-6, "ulp_factor": 8},
    "confidence": {"relative_floor": 2e-6, "absolute_floor": 1e-6, "ulp_factor": 8},
    "sky": {"relative_floor": 2e-6, "absolute_floor": 1e-4, "ulp_factor": 8},
}
_HEADER_IGNORED = {"CHECKSUM", "DATASUM", "DATE", "WMGENID", "EXTNAME", "COMMENT", "HISTORY", "EXTEND"}
_COMPRESSION_HEADER_KEYS = {
    "ZIMAGE",
    "ZSIMPLE",
    "ZTENSION",
    "ZBITPIX",
    "ZNAXIS",
    "ZPCOUNT",
    "ZGCOUNT",
    "ZCMPTYPE",
    "ZQUANTIZ",
    "ZDITHER0",
}
_COMPRESSION_HEADER_PREFIXES = ("ZNAXIS", "ZTILE", "ZNAME", "ZVAL")
_STRUCTURAL_HEADER_KEYS = {
    "SIMPLE",
    "XTENSION",
    "BITPIX",
    "NAXIS",
    "PCOUNT",
    "GCOUNT",
    "TFIELDS",
}


def _numeric_tolerances(kind: str, dtype) -> tuple[float, float]:
    """Return dtype-aware limits for reproducible floating-point products.

    Floors cover the documented product quantisation; the ULP term covers the
    rounding incurred when a product is written at the compared dtype.
    """
    policy = _PRODUCT_TOLERANCE_POLICY[kind]
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.floating):
        raise TypeError(f"numeric tolerance requires a floating dtype, got {dtype}")
    epsilon = np.finfo(dtype).eps
    return (
        max(float(policy["relative_floor"]), float(policy["ulp_factor"]) * epsilon),
        max(float(policy["absolute_floor"]), float(policy["ulp_factor"]) * epsilon),
    )


def expected_product_names(
    records: list[dict],
    *,
    workers: int,
    flat: str | None,
    write_mask: bool,
    all_products: bool,
    out_suffix: str = "",
    file_tag: str = "",
    include_worker_tag: bool = True,
) -> set[str]:
    names = set()
    for record in records:
        worker_tag = f".w{workers}" if include_worker_tag else ""
        tag = f"{record['safe_id']}{out_suffix}{file_tag}{worker_tag}"
        if flat:
            tag += ".flat"
        suffixes = [".weight.fits"]
        if write_mask or all_products:
            suffixes.append(".mask.fits")
        if all_products:
            suffixes.extend(
                [
                    ".ivar.fits",
                    ".sky.fits",
                    ".weight_raw.fits",
                    ".weight.bad.fits",
                    ".weight.sat.fits",
                    ".weight.cr.fits",
                    ".weight.obj.fits",
                    ".weight.streak.fits",
                    ".weight.nodata.fits",
                ]
            )
        names.update(f"{tag}{suffix}" for suffix in suffixes)
    return names


def _product_files(directory: Path, since: float | None) -> dict[str, Path]:
    files = {}
    for path in sorted(Path(directory).glob("*")):
        if not path.is_file() or not path.name.endswith((".fits", ".fits.fz")):
            continue
        if since is not None:
            try:
                if path.stat().st_mtime < since - 1.0:
                    continue
            except OSError:
                continue
        files[path.name] = path
    return files


def _header_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return value.strip() if isinstance(value, str) else value


def _hdu_identity(header, index: int, *, ignore_extname: bool = False):
    extname = _header_value(header.get("EXTNAME"))
    ccd = None
    for key in ("CCDNAME", "CCDNAM", "CCDID", "CHIPID"):
        value = _header_value(header.get(key))
        if value not in (None, ""):
            ccd = str(value).upper()
            break
    if ignore_extname:
        extname = None
    if extname not in (None, ""):
        return ("EXTNAME", str(extname).upper())
    if ccd not in (None, ""):
        return ("CCD", ccd)
    return None


def _header_metadata(header):
    result = {}
    for key in header.keys():
        key = str(key).upper()
        if (
            key in _HEADER_IGNORED
            or key in _STRUCTURAL_HEADER_KEYS
            or key in _COMPRESSION_HEADER_KEYS
            or key.startswith("NAXIS")
            or key.startswith(_COMPRESSION_HEADER_PREFIXES)
        ):
            continue
        if key.startswith(("TTYPE", "TUNIT", "TFORM")):
            continue
        result[key] = _header_value(header[key])
    return result


def _product_kind(path: Path, header) -> str:
    filename = path.name.lower()
    artifact = str(_header_value(header.get("WMART")) or "").lower()
    if (
        artifact == "quality_mask"
        or ".mask." in filename
        or any(
            token in filename
            for token in (
                ".bad.",
                ".sat.",
                ".cr.",
                ".obj.",
                ".streak.",
                ".nodata.",
                "_bad_",
                "_sat_",
                "_cr_",
                "_obj_",
                "_streak_",
                "_nodata_",
            )
        )
    ):
        return "mask"
    if artifact == "inverse_variance" or ".ivar." in filename:
        return "inverse_variance"
    if artifact == "confidence" or "confidence" in filename:
        return "confidence"
    if artifact == "sky" or artifact == "sky_mesh" or ".sky." in filename:
        return "sky"
    if artifact == "weight" and ".weight_raw." in filename:
        return "weight"
    return "normalized_weight"


def _semantic_problem(path: Path, header, kind: str) -> str | None:
    artifact = _header_value(header.get("WMART"))
    semantics = _header_value(header.get("WMSEM"))
    if artifact is None or semantics is None:
        return f"{path.name} is missing WMART/WMSEM contract metadata for {kind}"
    artifact = str(artifact or "").lower()
    semantics = str(semantics or "")
    allowed = {
        "mask": {
            ("quality_mask", "named_quality_bits"),
            ("bad_mask", "boolean_mask"),
            ("saturation_mask", "boolean_mask"),
            ("cosmic_ray_mask", "boolean_mask"),
            ("object_mask", "boolean_mask"),
            ("streak_mask", "boolean_mask"),
            ("nodata_mask", "boolean_mask"),
        },
        "inverse_variance": {("inverse_variance", "inverse_variance_adu^-2")},
        "normalized_weight": {("weight", "masked_inverse_variance"), ("weight", "inverse_variance_adu^-2")},
        "weight": {("weight", "masked_inverse_variance"), ("weight", "inverse_variance_adu^-2")},
        "confidence": {
            ("confidence", "normalized_weight_0_to_1"),
            ("confidence", "normalized_weight_0_to_100"),
        },
        "sky": {("sky", "background_adu"), ("sky_mesh", "background_adu")},
    }
    if (artifact, semantics) not in allowed[kind]:
        return f"{path.name} declares incompatible {artifact}/{semantics} metadata for {kind}"
    return None


def _read_product_records(handle, *, ignore_extname: bool):
    records = []
    primary_metadata = {}
    for index, hdu in enumerate(handle):
        header = hdu.read_header()
        info = hdu.get_info()
        dims = tuple(info.get("dims") or ())
        if index == 0 and not dims and header.get("XTENSION") is None:
            primary_metadata = _header_metadata(header)
            continue
        identity = _hdu_identity(header, index, ignore_extname=ignore_extname)
        if identity is None:
            raise ValueError(f"HDU {index} has no authoritative EXTNAME or CCD identity")
        records.append(
            {
                "index": index,
                "header": header,
                "dims": dims,
                "identity": identity,
            }
        )
    if not records:
        raise ValueError("product file contains no nonempty authoritative HDUs")
    return records, primary_metadata


def _identity_map(records, side: str):
    result = {}
    for record in records:
        identity = record["identity"]
        if identity in result:
            raise ValueError(f"duplicate HDU identity {identity} in {side}")
        result[identity] = record
    return result


def _compare_product_file(path: Path, base: Path, *, ignore_extname: bool) -> list[str]:
    with fitsio.FITS(str(path)) as f_new, fitsio.FITS(str(base)) as f_base:
        new_records, new_primary_metadata = _read_product_records(f_new, ignore_extname=ignore_extname)
        base_records, base_primary_metadata = _read_product_records(f_base, ignore_extname=ignore_extname)
        problems = []
        if new_primary_metadata != base_primary_metadata:
            changed = sorted(set(new_primary_metadata) | set(base_primary_metadata))
            changed = [key for key in changed if new_primary_metadata.get(key) != base_primary_metadata.get(key)]
            problems.append(f"primary metadata differs: {', '.join(changed)}")
        if len(new_records) != len(base_records):
            problems.append(f"hdu count {len(new_records)} != {len(base_records)}")
        new_order = [record["identity"] for record in new_records]
        base_order = [record["identity"] for record in base_records]
        if new_order != base_order:
            problems.append(f"HDU ordering differs: {new_order} vs {base_order}")
        new_by_identity = _identity_map(new_records, "current")
        base_by_identity = _identity_map(base_records, "baseline")
        for identity in sorted(set(new_by_identity) | set(base_by_identity), key=str):
            new = new_by_identity.get(identity)
            old = base_by_identity.get(identity)
            if new is None or old is None:
                problems.append(f"HDU identity missing: {identity}")
                continue
            if new["dims"] != old["dims"]:
                problems.append(f"HDU {identity} shape {new['dims']} vs {old['dims']}")
                continue
            kind = _product_kind(path, new["header"])
            semantic_problem = _semantic_problem(path, new["header"], kind)
            if semantic_problem:
                problems.append(semantic_problem)
            baseline_semantic_problem = _semantic_problem(base, old["header"], _product_kind(base, old["header"]))
            if baseline_semantic_problem:
                problems.append(baseline_semantic_problem)
            metadata_new = _header_metadata(new["header"])
            metadata_old = _header_metadata(old["header"])
            if metadata_new != metadata_old:
                changed = sorted(set(metadata_new) | set(metadata_old))
                changed = [key for key in changed if metadata_new.get(key) != metadata_old.get(key)]
                problems.append(f"HDU {identity} metadata differs: {', '.join(changed)}")
            if not new["dims"]:
                continue
            data_new = f_new[new["index"]].read()
            data_old = f_base[old["index"]].read()
            if kind == "mask":
                if data_new.dtype != data_old.dtype:
                    problems.append(f"HDU {identity} dtype {data_new.dtype} vs {data_old.dtype}")
                    continue
                equal = np.array_equal(data_new, data_old)
            else:
                if not np.issubdtype(data_new.dtype, np.floating) or not np.issubdtype(data_old.dtype, np.floating):
                    problems.append(f"HDU {identity} requires floating dtype, got {data_new.dtype} vs {data_old.dtype}")
                    continue
                if data_new.dtype != data_old.dtype:
                    problems.append(f"HDU {identity} dtype {data_new.dtype} vs {data_old.dtype}")
                    continue
                rtol, atol = _numeric_tolerances(kind, data_new.dtype)
                equal = np.allclose(data_new, data_old, rtol=rtol, atol=atol, equal_nan=True)
            if not equal:
                if kind == "mask":
                    differing = int(np.count_nonzero(data_new != data_old))
                else:
                    differing = int(
                        np.count_nonzero(~np.isclose(data_new, data_old, rtol=rtol, atol=atol, equal_nan=True))
                    )
                problems.append(f"HDU {identity} {kind} differs at {differing} pixel(s)")
    return problems


def compare_products(
    this_dir: Path,
    baseline_dir: Path,
    *,
    expected_files: list[str] | set[str] | None = None,
    since: float | None = None,
    ignore_extname: bool = False,
) -> dict:
    current = _product_files(Path(this_dir), since)
    baseline = _product_files(Path(baseline_dir), None)
    current_names = set(current)
    baseline_names = set(baseline)
    expected = set(expected_files) if expected_files is not None else current_names | baseline_names
    missing_in_current = expected - current_names
    missing_in_baseline = expected - baseline_names
    unexpected_in_this = current_names - expected
    unexpected_in_baseline = baseline_names - expected
    report: dict = {
        "expected_file_count": len(expected),
        "file_count": len(current_names & expected),
        "identical": 0,
        "different": 0,
        "missing": sorted(missing_in_baseline),
        "missing_in_baseline": sorted(missing_in_baseline),
        "missing_in_this": sorted(missing_in_current),
        "unexpected_in_this": sorted(unexpected_in_this),
        "unexpected_in_baseline": sorted(unexpected_in_baseline),
        "details": [],
    }
    for name in sorted(expected & current_names & baseline_names):
        try:
            problems = _compare_product_file(current[name], baseline[name], ignore_extname=ignore_extname)
        except Exception as exc:
            problems = [f"read failed: {exc}"]
        if problems:
            report["different"] += 1
            report["details"].append({"file": name, "problems": problems})
        else:
            report["identical"] += 1
    report["ok"] = not (
        report["different"]
        or report["missing_in_baseline"]
        or report["missing_in_this"]
        or report["unexpected_in_this"]
        or report["unexpected_in_baseline"]
        or not report["expected_file_count"]
    )
    return report
