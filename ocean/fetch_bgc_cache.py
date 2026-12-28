#!/usr/bin/env python3
"""
Copernicus Marine Service (CMEMS) Global Ocean Biogeochemistry Hindcast
Per-Month Cache Builder for OpenSpace Ocean Profile Navigator.

Downloads monthly global 3D biogeochemical profiles (Nitrate, Phosphate, Silicate,
Dissolved Oxygen, pH) from GLOBAL_MULTIYEAR_BGC_001_029
(`cmems_mod_glo_bgc_my_0.25deg_P1M-m`), saves one JSON file per month into
`./bgc_cache/bgc_YYYY_MM.json`, and skips months that already exist so
downloads can be safely stopped and resumed.

Authentication:
    export COPERNICUSMARINE_SERVICE_USERNAME="your_username"
    export COPERNICUSMARINE_SERVICE_PASSWORD="your_password"

Usage:
    pip install copernicusmarine xarray netcdf4 tqdm
    python3 fetch_bgc_cache.py
"""

import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    import copernicusmarine
    import numpy as np
except ImportError as exc:
    print(
        f"Missing required dependency: {exc}\n"
        "Install with: pip install copernicusmarine xarray netcdf4 tqdm",
        file=sys.stderr,
    )
    sys.exit(1)

# ==============================================================================
# USER CONFIGURATION
# ==============================================================================
START_YEAR = 1993
END_YEAR = 2024

CACHE_DIR = "bgc_cache"
SKIP_EXISTING = True  # Set False to overwrite existing bgc_YYYY_MM.json files

# Full native resolution (0.25 deg x 0.25 deg, 75 depth levels).
# Note: at stride 1, a single monthly JSON file can be very large (hundreds of MB).
# Increase LAT_STRIDE / LON_STRIDE (e.g., 4 for 1 deg, 8 for 2 deg) if needed.
LAT_STRIDE = 8
LON_STRIDE = 8
DEPTH_STRIDE = 2

DATASET_ID = "cmems_mod_glo_bgc_my_0.25deg_P1M-m"

# Verified variables in cmems_mod_glo_bgc_my_0.25deg_P1M-m (version 202406):
# ['chl', 'fe', 'no3', 'nppv', 'o2', 'ph', 'phyc', 'po4', 'si', 'spco2']
VARS = {
    "no3": "no3",  # Nitrate (mmol m-3)
    "po4": "po4",  # Phosphate (mmol m-3)
    "si": "si",    # Dissolved Silicon / Silicate (mmol m-3)
    "o2": "o2",    # Dissolved Oxygen (mmol m-3)
    "ph": "ph",    # pH (total scale)
}

# Decimal rounding precision per variable to keep JSON sizes manageable
ROUND_DIGITS = {
    "no3": 2,
    "po4": 3,
    "si": 2,
    "o2": 1,
    "ph": 3,
    "chl": 3,
    "fe": 4,
    "phyc": 2,
}
# ==============================================================================


def log(msg: str):
    if HAS_TQDM:
        tqdm.write(msg)
    else:
        print(msg, flush=True)


def iter_with_progress(iterable, desc="", total=None, unit="it", leave=True):
    if HAS_TQDM:
        return tqdm(iterable, desc=desc, total=total, unit=unit, leave=leave)
    return iterable


def check_credentials():
    user = os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME")
    pw = os.environ.get("COPERNICUSMARINE_SERVICE_PASSWORD")
    if not user or not pw:
        log(
            "[warn] COPERNICUSMARINE_SERVICE_USERNAME and/or "
            "COPERNICUSMARINE_SERVICE_PASSWORD not set in environment.\n"
            "       Falling back to any saved `copernicusmarine login` credentials."
        )
    return user, pw


def verify_variables(user, pw):
    """Fail fast before looping over years if any configured variable is missing."""
    kwargs = {"dataset_id": DATASET_ID}
    if user:
        kwargs["username"] = user
    if pw:
        kwargs["password"] = pw

    log(f"Verifying variables in {DATASET_ID}...")
    ds = copernicusmarine.open_dataset(**kwargs)
    try:
        available = set(str(v) for v in ds.data_vars)
        missing = [f"{k}->{v}" for k, v in VARS.items() if v not in available]
        if missing:
            log(f"[error] Missing variable(s): {', '.join(missing)}")
            log(f"        Available variables: {sorted(available)}")
            sys.exit(1)
        log(f"[ok] All {len(VARS)} variables verified: {', '.join(VARS.values())}")
    finally:
        ds.close()


def update_manifest():
    """Scan CACHE_DIR and write manifest.json listing available bgc_YYYY_MM.json files."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    months = {}
    for fname in sorted(os.listdir(CACHE_DIR)):
        if not fname.endswith(".json") or fname == "manifest.json":
            continue
        m_mo = re.match(r"^bgc_(\d{4})_(\d{2})\.json$", fname)
        if m_mo:
            months[f"{m_mo.group(1)}-{m_mo.group(2)}"] = fname

    manifest = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": f"Copernicus Marine {DATASET_ID}",
        "months": months,
    }
    manifest_path = os.path.join(CACHE_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as out:
        json.dump(manifest, out, indent=2)


def open_month_dataset(cmems_vars: list, start_iso: str, end_iso: str, user, pw):
    kwargs = {
        "dataset_id": DATASET_ID,
        "variables": cmems_vars,
        "start_datetime": start_iso,
        "end_datetime": end_iso,
    }
    if user:
        kwargs["username"] = user
    if pw:
        kwargs["password"] = pw
    return copernicusmarine.open_dataset(**kwargs)


def build_month(year: int, month: int, user, pw):
    out_path = os.path.join(CACHE_DIR, f"bgc_{year:04d}_{month:02d}.json")
    if SKIP_EXISTING and os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        return "skipped", os.path.getsize(out_path)

    start_iso = f"{year:04d}-{month:02d}-01T00:00:00"
    end_iso = f"{year:04d}-12-31T23:59:59" if month == 12 else f"{year:04d}-{month + 1:02d}-01T00:00:00"

    cmems_vars = sorted(set(VARS.values()))
    log(f"  [fetch] {year:04d}-{month:02d}: opening {DATASET_ID} ({', '.join(cmems_vars)})")

    try:
        ds = open_month_dataset(cmems_vars, start_iso, end_iso, user, pw)
    except Exception as exc:
        log(f"  [warn] {year:04d}-{month:02d} open_dataset failed: {exc}")
        return "failed", 0

    try:
        lats_full = np.asarray(ds["latitude"].values, dtype=float)
        lons_full = np.asarray(ds["longitude"].values, dtype=float)
        deps_full = np.asarray(ds["depth"].values, dtype=float)

        lat_idx = np.arange(0, len(lats_full), LAT_STRIDE)
        lon_idx = np.arange(0, len(lons_full), LON_STRIDE)
        dep_idx = np.arange(0, len(deps_full), DEPTH_STRIDE)

        lats = [round(float(lats_full[i]), 4) for i in lat_idx]
        lons = [round(float(lons_full[i] % 360.0), 4) for i in lon_idx]
        levels = [round(float(deps_full[i]), 2) for i in dep_idx]

        cubes = {}
        for out_key, cmems_var in iter_with_progress(
            VARS.items(), desc=f"  {year:04d}-{month:02d} read", unit="var", leave=False
        ):
            arr = ds[cmems_var].isel(
                time=0,
                depth=dep_idx,
                latitude=lat_idx,
                longitude=lon_idx,
            ).values
            cubes[out_key] = np.asarray(arr, dtype=float)

        if not cubes:
            return "failed", 0

        cells = {}
        first_cube = next(iter(cubes.values()))
        valid_mask = np.isfinite(first_cube)
        has_water = np.sum(valid_mask, axis=0) >= 2
        water_ys, water_xs = np.where(has_water)

        for yi, xi in iter_with_progress(
            zip(water_ys.tolist(), water_xs.tolist()),
            desc=f"  {year:04d}-{month:02d} pack",
            total=len(water_ys),
            unit="cell",
            leave=False,
        ):
            valid_zi = np.where(valid_mask[:, yi, xi])[0]
            if len(valid_zi) < 2:
                continue

            col = {"z": [levels[int(zi)] for zi in valid_zi]}
            for out_key, cube in cubes.items():
                digits = ROUND_DIGITS.get(out_key, 2)
                col[out_key] = [
                    round(float(cube[int(zi), yi, xi]), digits)
                    if math.isfinite(float(cube[int(zi), yi, xi]))
                    else None
                    for zi in valid_zi
                ]
            cells[f"{yi}_{xi}"] = col

        date_key = f"{year:04d}-{month:02d}-01"
        payload = {
            "meta": {
                "source": f"Copernicus Marine {DATASET_ID}",
                "time_mode": "monthly",
                "year": year,
                "month": month,
                "lats": lats,
                "lons": lons,
                "levels": levels,
                "lat_stride": LAT_STRIDE,
                "lon_stride": LON_STRIDE,
                "depth_stride": DEPTH_STRIDE,
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "snapshots": {date_key: cells},
        }

        with open(out_path, "w", encoding="utf-8") as out:
            json.dump(payload, out, separators=(",", ":"))

        return "built", os.path.getsize(out_path)
    finally:
        ds.close()


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    user, pw = check_credentials()
    verify_variables(user, pw)

    years = list(range(START_YEAR, END_YEAR + 1))
    log(f"Building Copernicus BGC per-month cache ({START_YEAR}–{END_YEAR}) in ./{CACHE_DIR}/")
    log(f"Strides: lat={LAT_STRIDE}, lon={LON_STRIDE}, depth={DEPTH_STRIDE}")

    built_total = 0
    skipped_total = 0
    failed_total = 0

    for year in iter_with_progress(years, desc="Years", unit="yr"):
        t0 = time.time()
        yr_built = 0
        yr_skipped = 0
        yr_failed = 0

        for month in iter_with_progress(range(1, 13), desc=f"  {year} months", unit="mo", leave=False):
            status, size_bytes = build_month(year, month, user, pw)
            if status == "built":
                yr_built += 1
                log(f"  [saved] bgc_{year:04d}_{month:02d}.json ({size_bytes / (1024.0 * 1024.0):.1f} MB)")
            elif status == "skipped":
                yr_skipped += 1
            else:
                yr_failed += 1

        built_total += yr_built
        skipped_total += yr_skipped
        failed_total += yr_failed
        log(
            f"[done] {year}: built {yr_built}, skipped {yr_skipped}, failed {yr_failed} "
            f"in {time.time() - t0:.1f}s"
        )
        update_manifest()

    update_manifest()
    log(f"\nFinished! Built: {built_total} | Skipped: {skipped_total} | Failed: {failed_total}")
    log(f"Manifest updated at ./{CACHE_DIR}/manifest.json")


if __name__ == "__main__":
    main()