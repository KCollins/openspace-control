#!/usr/bin/env python3
"""
NOAA CPC GODAS Pentad (5-Day) GRIB Cache Builder — November 2026.

Downloads global pentad GRIB files from NOAA CPC:
    https://ftp.cpc.ncep.noaa.gov/godas/pentad/2026/
Converts Temperature, Salinity, Zonal/Meridional/Vertical Currents to the same
compact JSON format used by OpenSpace Ocean Profile Navigator, saves to:
    ./godas_cache/godas_pentad_2026_11.json
and updates ./godas_cache/manifest.json.

Requirements:
    pip install tqdm pygrib numpy
    (or: conda install -c conda-forge pygrib tqdm)

Usage:
    python3 fetch_godas_pentad_nov2026.py
"""

import json
import math
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
import numpy as np
import eccodes

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    import numpy as np
    import pygrib
except ImportError as exc:
    print(f"Missing required dependency: {exc}")
    print("Install with: pip install pygrib numpy tqdm  (or conda install -c conda-forge pygrib tqdm)")
    sys.exit(1)

from fetch_godas_cache import (
    compute_bgc_horizons,
    compute_mld,
    compute_thermocline,
    update_manifest,
)

# ==============================================================================
# USER CONFIGURATION
# ==============================================================================
TARGET_YEAR = 2026
TARGET_MONTH = 11  # November

BASE_URL = f"https://ftp.cpc.ncep.noaa.gov/godas/pentad/{TARGET_YEAR}/"
CACHE_DIR = "godas_cache"
TMP_GRB_DIR = os.path.join(CACHE_DIR, "_tmp_grb")
OUTPUT_FILE = os.path.join(CACHE_DIR, f"godas_pentad_{TARGET_YEAR}_{TARGET_MONTH:02d}.json")
KEEP_RAW_GRIB = False  # Set True if you want to keep the ~39 MB .grb files

LAT_STRIDE = 6
LON_STRIDE = 2
DEPTH_STRIDE = 1
INCLUDE_CURRENTS = True

# Standard GODAS GRIB1 parameter shortNames / names (checked in order)
VAR_MATCHERS = {
    "temp": ("pottmp", "pot", "temperature"),
    "salt": ("salt", "salinity"),
    "ucur": ("ucur", "u-component of current", "ugrd"),
    "vcur": ("vcur", "v-component of current", "vgrd"),
    "dzdt": ("dzdt", "vertical velocity"),
}
# ==============================================================================


def log(msg: str):
    if HAS_TQDM:
        tqdm.write(msg)
    else:
        print(msg, flush=True)


def list_pentad_grb_files(year: int, month: int):
    """Scrape CPC HTTPS directory listing for godas.P.YYYYMM*.grb."""
    req = urllib.request.Request(BASE_URL, headers={"User-Agent": "OpenSpace-GODAS-Pentad/2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    pattern = rf'href="(godas\.P\.({year:04d}{month:02d}\d{{2}})\.grb)"'
    found = sorted(set(re.findall(pattern, html)))
    return [(fname, f"{d[:4]}-{d[4:6]}-{d[6:8]}") for fname, d in found]


def download_file(url: str, dest_path: str):
    req = urllib.request.Request(url, headers={"User-Agent": "OpenSpace-GODAS-Pentad/2.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        chunk_size = 64 * 1024
        with open(dest_path, "wb") as out:
            if HAS_TQDM and total > 0:
                with tqdm(total=total, unit="B", unit_scale=True, desc=f"  dl {os.path.basename(dest_path)}", leave=False) as bar:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out.write(chunk)
                        bar.update(len(chunk))
            else:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)


def match_var_key(grb_msg, active_vars):
    sname = (getattr(grb_msg, "shortName", "") or "").lower()
    name = (getattr(grb_msg, "name", "") or "").lower()
    for v_key in active_vars:
        tokens = VAR_MATCHERS[v_key]
        if sname in tokens or any(tok in name for tok in tokens):
            return v_key
    return None


# GODAS GRIB1 indicatorOfParameter codes (NCEP Table 2 / Table 128)
# (We also fall back to shortName / name matching.)
PARAM_CODE_MAP = {
    13: "temp",  # Potential temperature (POT)
    88: "salt",  # Salinity (SALTY)
    49: "ucur",  # U-component of current (UOGRD)
    50: "vcur",  # V-component of current (VOGRD)
    40: "dzdt",  # Geometric vertical velocity (DZDT)
}

VAR_MATCHERS = {
    "temp": ("pottmp", "pot", "temperature"),
    "salt": ("salt", "salty", "salinity"),
    "ucur": ("ucur", "uogrd", "u-component of current", "ugrd"),
    "vcur": ("vcur", "vogrd", "v-component of current", "vgrd"),
    "dzdt": ("dzdt", "vertical velocity"),
}


def safe_get(gid, key, default=None):
    try:
        return eccodes.codes_get(gid, key)
    except Exception:
        return default


def match_var_key_eccodes(gid, active_vars):
    p_code = safe_get(gid, "indicatorOfParameter")
    if p_code in PARAM_CODE_MAP and PARAM_CODE_MAP[p_code] in active_vars:
        return PARAM_CODE_MAP[p_code]

    sname = str(safe_get(gid, "shortName", "") or "").lower()
    name = str(safe_get(gid, "name", "") or "").lower()
    for v_key in active_vars:
        tokens = VAR_MATCHERS[v_key]
        if sname in tokens or any(tok in name for tok in tokens):
            return v_key
    return None


def parse_pentad_grib(grb_path: str, active_vars):
    """
    Parse a single GODAS pentad GRIB1 file directly via eccodes, bypassing
    pygrib's setdates() crash on timeRangeIndicator=7.
    """
    data = {v: {} for v in active_vars}
    lats = None
    lons = None

    with open(grb_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                t_lvl = str(safe_get(gid, "typeOfLevel", "") or "")
                lvl_type_num = safe_get(gid, "indicatorOfTypeOfLevel")
                # GRIB1 code 160 = depthBelowSea (meters)
                if lvl_type_num != 160 and t_lvl not in (
                    "depthBelowSea",
                    "depthBelowLandLayer",
                    "depthBelowSeaLayer",
                ):
                    continue

                v_key = match_var_key_eccodes(gid, active_vars)
                if v_key is None:
                    continue

                lvl = int(round(float(eccodes.codes_get(gid, "level"))))
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))

                vals = eccodes.codes_get_values(gid).reshape((nj, ni))
                missing = float(safe_get(gid, "missingValue", 9999.0))
                mask = (~np.isfinite(vals)) | (vals == missing) | (np.abs(vals) > 1e10)
                masked_vals = np.ma.array(vals, mask=mask)

                if lats is None or lons is None:
                    lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                    lat_last = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                    lon_first = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                    lon_last = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
                    lats = np.linspace(lat_first, lat_last, nj)
                    lons = np.linspace(lon_first, lon_last, ni) % 360.0

                data[v_key][lvl] = masked_vals
            finally:
                eccodes.codes_release(gid)

    if lats is None or lons is None:
        raise RuntimeError(f"No depth-level ocean records matched in {grb_path}")

    all_levels = sorted({lvl for v in active_vars for lvl in data[v].keys()})
    return lats, lons, all_levels, data

def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(TMP_GRB_DIR, exist_ok=True)

    active_vars = ["temp", "salt"] + (["ucur", "vcur", "dzdt"] if INCLUDE_CURRENTS else [])
    log(f"Checking {BASE_URL} for {TARGET_YEAR}-{TARGET_MONTH:02d} pentad GRIB files...")

    files = list_pentad_grb_files(TARGET_YEAR, TARGET_MONTH)
    if not files:
        log(f"No godas.P.{TARGET_YEAR}{TARGET_MONTH:02d}*.grb files found at {BASE_URL}")
        sys.exit(1)

    log(f"Found {len(files)} pentad files: {[f[1] for f in files]}")

    snapshots = {}
    out_lats = None
    out_lons = None
    out_levels = None
    bgc_cache = None

    iterator = tqdm(files, desc="Pentads", unit="file") if HAS_TQDM else files
    for fname, date_key in iterator:
        grb_path = os.path.join(TMP_GRB_DIR, fname)
        if not os.path.exists(grb_path) or os.path.getsize(grb_path) < 1024 * 1024:
            download_file(f"{BASE_URL}{fname}", grb_path)
        else:
            log(f"  [cached] {fname}")

        t0 = time.time()
        lats, lons, levels, data = parse_pentad_grib(grb_path, active_vars)

        lat_indices = list(range(0, len(lats), LAT_STRIDE))
        lon_indices = list(range(0, len(lons), LON_STRIDE))
        dep_indices = list(range(0, len(levels), DEPTH_STRIDE))

        if out_lats is None:
            out_lats = [round(float(lats[i]), 4) for i in lat_indices]
            out_lons = [round(float(lons[i]), 4) for i in lon_indices]
            out_levels = [int(levels[i]) for i in dep_indices]
            bgc_cache = {
                (yi, xi): compute_bgc_horizons(out_lats[yi], out_lons[xi])
                for yi in range(len(lat_indices))
                for xi in range(len(lon_indices))
            }

        sel_levels = [levels[i] for i in dep_indices]
        cells = {}

        for yi, orig_y in enumerate(lat_indices):
            for xi, orig_x in enumerate(lon_indices):
                valid_levels = []
                for lvl in sel_levels:
                    t_arr = data.get("temp", {}).get(lvl)
                    s_arr = data.get("salt", {}).get(lvl)
                    t_ok = t_arr is not None and not np.ma.is_masked(t_arr[orig_y, orig_x]) and math.isfinite(float(t_arr[orig_y, orig_x]))
                    s_ok = s_arr is not None and not np.ma.is_masked(s_arr[orig_y, orig_x]) and math.isfinite(float(s_arr[orig_y, orig_x]))
                    if t_ok or s_ok:
                        valid_levels.append(lvl)

                if len(valid_levels) < 2:
                    continue

                col = {"z": valid_levels}
                for v_key in active_vars:
                    arr = []
                    for lvl in valid_levels:
                        grid2d = data.get(v_key, {}).get(lvl)
                        if grid2d is None or np.ma.is_masked(grid2d[orig_y, orig_x]):
                            arr.append(None)
                            continue
                        val = float(grid2d[orig_y, orig_x])
                        if not math.isfinite(val) or abs(val) > 1e10:
                            arr.append(None)
                            continue
                        if v_key == "temp" and val > 150.0:
                            val -= 273.15
                        elif v_key == "salt" and 0.0 < val < 1.0:
                            val *= 1000.0
                        elif v_key == "dzdt":
                            val *= 1000.0
                        digits = 4 if v_key in ("ucur", "vcur", "dzdt") else 2
                        arr.append(round(val, digits))
                    col[v_key] = arr

                bgc = bgc_cache[(yi, xi)]
                col["horizons"] = {
                    "mld": compute_mld(valid_levels, col.get("temp", []), col.get("salt", [])),
                    "thermocline": compute_thermocline(valid_levels, col.get("temp", [])),
                    "omz": bgc["omz"],
                    "lysocline": bgc["lysocline"],
                    "ccd": bgc["ccd"],
                }
                cells[f"{yi}_{xi}"] = col

        snapshots[date_key] = cells
        log(f"  [done] {date_key}: {len(cells):,} ocean columns ({time.time() - t0:.1f}s)")

        if not KEEP_RAW_GRIB and os.path.exists(grb_path):
            os.remove(grb_path)

    payload = {
        "meta": {
            "source": f"NOAA CPC GODAS Pentad ({TARGET_YEAR}-{TARGET_MONTH:02d})",
            "time_mode": "pentad",
            "year": TARGET_YEAR,
            "month": TARGET_MONTH,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "lats": out_lats,
            "lons": out_lons,
            "levels": out_levels,
        },
        "snapshots": snapshots,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        json.dump(payload, out, separators=(",", ":"))

    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    log(f"\nSaved {len(snapshots)} pentad snapshots to {OUTPUT_FILE} ({size_mb:.1f} MB)")
    update_manifest()
    log(f"Manifest updated at ./{CACHE_DIR}/manifest.json")


if __name__ == "__main__":
    main()
