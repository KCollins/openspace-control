#!/usr/bin/env python3
"""
NOAA PSL GODAS Local Cache Builder for OpenSpace Stommel & Ocean Profile Navigator.

Downloads a global 3D ocean profile grid (Temperature, Salinity, Zonal/Meridional/Vertical
Currents) from NOAA PSL's THREDDS OPeNDAP server over a user-configurable date range,
averages across the selected months, and writes a compact `godas_profile_cache.json`
file right next to the HTML controller.

Usage:
    python3 fetch_godas_cache.py
"""

import json
import math
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone

# ==============================================================================
# USER CONFIGURATION (Edit these values to change the cached date range/grid)
# ==============================================================================
START_DATE = "2026-01-01"   # Inclusive (YYYY-MM-DD)
END_DATE   = "2026-12-01"   # Inclusive (YYYY-MM-DD)

# Output filename loaded automatically by bgc_bathymetry.html
OUTPUT_FILE = "godas_profile_cache.json"

# Spatial stride on native GODAS grid (native: 0.333° lat x 1.0° lon, 418 x 360)
# LAT_STRIDE=6, LON_STRIDE=2 -> ~2° x 2° global grid (~70 x 180 cells, ~2-4 MB JSON)
# LAT_STRIDE=3, LON_STRIDE=1 -> ~1° x 1° global grid (~140 x 360 cells, ~10-15 MB JSON)
LAT_STRIDE = 6
LON_STRIDE = 2

# Depth stride on 40 GODAS vertical levels (1 = all 40 levels from 5 m to 4478 m)
DEPTH_STRIDE = 1

# Variables to fetch from https://psl.noaa.gov/thredds/dodsC/Datasets/godas/
VARIABLES = {
    "temp": "pottmp",  # Potential temperature (K -> converted to °C)
    "salt": "salt",    # Salinity (kg/kg -> converted to PSU)
    "ucur": "ucur",    # Zonal current (m/s)
    "vcur": "vcur",    # Meridional current (m/s)
    "dzdt": "dzdt",    # Geometric vertical velocity (m/s -> converted to mm/s)
}

# Set to False if you only want Temperature & Salinity (2.5x faster download)
INCLUDE_CURRENTS = True
# ==============================================================================

BASE_OPENDAP = "https://psl.noaa.gov/thredds/dodsC/Datasets/godas"

GODAS_LATS = [-74.5 + i * (1.0 / 3.0) for i in range(418)]
GODAS_LONS = [0.5 + i * 1.0 for i in range(360)]
GODAS_LEVELS = [
    5, 15, 25, 35, 45, 55, 65, 75, 85, 95,
    105, 115, 125, 135, 145, 155, 165, 175, 185, 195,
    205, 215, 225, 238, 262, 303, 366, 459, 584, 747,
    949, 1193, 1479, 1807, 2174, 2579, 3016, 3483, 3972, 4478
]


def parse_year_months(start_str: str, end_str: str):
    """Return list of (year, month_index_0_based) tuples between start_str and end_str."""
    s = datetime.strptime(start_str, "%Y-%m-%d")
    e = datetime.strptime(end_str, "%Y-%m-%d")
    if e < s:
        raise ValueError(f"END_DATE ({end_str}) must be >= START_DATE ({start_str})")

    ym = []
    y, m = s.year, s.month
    while (y, m) <= (e.year, e.month):
        ym.append((y, m - 1))  # 0-based month index within yearly NetCDF file
        m += 1
        if m > 12:
            m = 1
            y += 1
    return ym


def fetch_text(url: str, retries: int = 3) -> str:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OpenSpace-GODAS-Cache/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"  [retry {attempt}/{retries}] {exc}")
            time.sleep(1.5 * attempt)
    return ""


def parse_opendap_4d_ascii(text: str, n_t: int, n_z: int, n_y: int, n_x: int):
    """Parse OPeNDAP ASCII output for var[t][z][y][x] into nested list [t][z][y][x]."""
    sep = text.find("---------------------------------------------")
    body = text[sep:] if sep >= 0 else text

    grid = [[[[None for _ in range(n_x)] for _ in range(n_y)] for _ in range(n_z)] for _ in range(n_t)]
    # THREDDS OPeNDAP ASCII emits rows either as "[t][z][y], v0, v1, ..." or "var[t][z][y], v0, v1, ..."
    row_re = re.compile(r"^(?:[^\[]+\s*)?\[(\d+)\]\[(\d+)\]\[(\d+)\]\s*,\s*(.+)$")

    parsed_rows = 0
    for raw_line in body.splitlines():
        line = raw_line.strip()
        m = row_re.match(line)
        if not m:
            continue
        ti, zi, yi = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if ti >= n_t or zi >= n_z or yi >= n_y:
            continue
        parsed_rows += 1
        parts = m.group(4).split(",")
        for xi in range(min(n_x, len(parts))):
            val_str = parts[xi].strip()
            try:
                val = float(val_str)
                if math.isfinite(val) and abs(val) < 1e10:
                    grid[ti][zi][yi][xi] = val
            except ValueError:
                pass

    if parsed_rows == 0:
        preview = "\n".join(body.splitlines()[:12])
        raise RuntimeError(f"OPeNDAP ASCII parser matched 0 rows. Server response preview:\n{preview}")

    return grid


def get_available_time_steps(var_nc_name: str, year: int) -> int:
    """Query the .dds descriptor to see how many months exist in `var.year.nc`."""
    dds_url = f"{BASE_OPENDAP}/{var_nc_name}.{year}.nc.dds"
    dds = fetch_text(dds_url)
    m = re.search(r"\[time\s*=\s*(\d+)\]", dds)
    return int(m.group(1)) if m else 12


def main():
    ym_list = parse_year_months(START_DATE, END_DATE)
    by_year = {}
    for y, m0 in ym_list:
        by_year.setdefault(y, []).append(m0)

    lat_indices = list(range(0, len(GODAS_LATS), LAT_STRIDE))
    lon_indices = list(range(0, len(GODAS_LONS), LON_STRIDE))
    dep_indices = list(range(0, len(GODAS_LEVELS), DEPTH_STRIDE))

    n_z, n_y, n_x = len(dep_indices), len(lat_indices), len(lon_indices)
    z_end = dep_indices[-1]
    y_end = lat_indices[-1]
    x_end = lon_indices[-1]

    active_vars = ["temp", "salt"] + (["ucur", "vcur", "dzdt"] if INCLUDE_CURRENTS else [])

    # Accumulators [var][z][y][x] -> (sum, count)
    sums = {v: [[[0.0] * n_x for _ in range(n_y)] for _ in range(n_z)] for v in active_vars}
    cnts = {v: [[[0] * n_x for _ in range(n_y)] for _ in range(n_z)] for v in active_vars}

    print(f"Building NOAA GODAS cache ({START_DATE} to {END_DATE})")
    print(f"Grid: {n_y} lats x {n_x} lons x {n_z} depths | Variables: {', '.join(active_vars)}")

    total_months_fetched = 0
    for year, requested_months in sorted(by_year.items()):
        year_any_fetched = False
        for v_key in active_vars:
            nc_var = VARIABLES[v_key]
            try:
                avail_steps = get_available_time_steps(nc_var, year)
            except Exception as exc:
                print(f"  Warning: Could not inspect {nc_var}.{year}.nc ({exc}). Skipping.")
                continue

            valid_months = [m for m in requested_months if m < avail_steps]
            if not valid_months:
                print(f"  Warning: {nc_var}.{year}.nc only has {avail_steps} months; none match requested range.")
                continue

            t_start, t_end = min(valid_months), max(valid_months)
            n_t = (t_end - t_start) + 1
            year_any_fetched = True

            slice_expr = (
                f"{nc_var}"
                f"[{t_start}:1:{t_end}]"
                f"[0:{DEPTH_STRIDE}:{z_end}]"
                f"[0:{LAT_STRIDE}:{y_end}]"
                f"[0:{LON_STRIDE}:{x_end}]"
            )
            url = f"{BASE_OPENDAP}/{nc_var}.{year}.nc.ascii?{slice_expr}"
            print(f"  Fetching {nc_var}.{year}.nc (months {t_start + 1}..{t_end + 1} of {avail_steps})...")
            ascii_data = fetch_text(url)
            if ascii_data.lstrip().startswith("Error {"):
                print(f"  Warning: OPeNDAP returned error for {nc_var}.{year}.nc:\n{ascii_data[:300]}")
                continue

            cube = parse_opendap_4d_ascii(ascii_data, n_t, n_z, n_y, n_x)

            for m0 in valid_months:
                ti = m0 - t_start
                for zi in range(n_z):
                    for yi in range(n_y):
                        for xi in range(n_x):
                            val = cube[ti][zi][yi][xi]
                            if val is None:
                                continue
                            # Unit normalization to match browser charts
                            if v_key == "temp" and val > 150.0:
                                val -= 273.15          # Kelvin -> Celsius
                            elif v_key == "salt" and 0.0 < val < 1.0:
                                val *= 1000.0          # kg/kg -> PSU
                            elif v_key == "dzdt":
                                val *= 1000.0          # m/s -> mm/s
                            sums[v_key][zi][yi][xi] += val
                            cnts[v_key][zi][yi][xi] += 1

        if year_any_fetched:
            total_months_fetched += len(requested_months)

    if total_months_fetched == 0:
        print("Error: No monthly slices were downloaded. Check date range or network connection.", file=sys.stderr)
        sys.exit(1)

    # Compact column-oriented dictionary keyed by "yi_xi" (ocean cells only)
    cells = {}
    for yi in range(n_y):
        for xi in range(n_x):
            # Find deepest valid water level at this lat/lon
            valid_levels = []
            for zi in range(n_z):
                if cnts["temp"][zi][yi][xi] > 0 or cnts["salt"][zi][yi][xi] > 0:
                    valid_levels.append(zi)
            if len(valid_levels) < 2:
                continue  # Land cell

            col = {"z": [GODAS_LEVELS[dep_indices[zi]] for zi in valid_levels]}
            for v_key in active_vars:
                arr = []
                for zi in valid_levels:
                    c = cnts[v_key][zi][yi][xi]
                    if c > 0:
                        digits = 4 if v_key in ("ucur", "vcur", "dzdt") else 2
                        arr.append(round(sums[v_key][zi][yi][xi] / c, digits))
                    else:
                        arr.append(None)
                col[v_key] = arr

            cells[f"{yi}_{xi}"] = col

    payload = {
        "meta": {
            "source": "NOAA PSL GODAS",
            "start_date": START_DATE,
            "end_date": END_DATE,
            "months_averaged": total_months_fetched,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "lats": [round(GODAS_LATS[i], 4) for i in lat_indices],
            "lons": [round(GODAS_LONS[i], 4) for i in lon_indices],
            "levels": [GODAS_LEVELS[i] for i in dep_indices],
        },
        "cells": cells,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        json.dump(payload, out, separators=(",", ":"))

    print(f"Saved {len(cells):,} ocean water columns to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
