#!/usr/bin/env python3
"""
NOAA PSL GODAS Local Cache Builder for OpenSpace Stommel & Ocean Profile Navigator.

Downloads a global 3D ocean profile grid (Temperature, Salinity, Zonal/Meridional/Vertical
Currents) from NOAA PSL's THREDDS OPeNDAP server over a user-configurable date range,
averages across the selected months, computes derived depth horizons (MLD, Thermocline,
CCD, Lysocline, OMZ), and writes a compact `godas_profile_cache.json` file right next
to the HTML controller.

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

OUTPUT_FILE = "godas_profile_cache.json"

LAT_STRIDE = 6
LON_STRIDE = 2
DEPTH_STRIDE = 1

VARIABLES = {
    "temp": "pottmp",  # Potential temperature (K -> converted to °C)
    "salt": "salt",    # Salinity (kg/kg -> converted to PSU)
    "ucur": "ucur",    # Zonal current (m/s)
    "vcur": "vcur",    # Meridional current (m/s)
    "dzdt": "dzdt",    # Geometric vertical velocity (m/s -> converted to mm/s)
}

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
    s = datetime.strptime(start_str, "%Y-%m-%d")
    e = datetime.strptime(end_str, "%Y-%m-%d")
    if e < s:
        raise ValueError(f"END_DATE ({end_str}) must be >= START_DATE ({start_str})")

    ym = []
    y, m = s.year, s.month
    while (y, m) <= (e.year, e.month):
        ym.append((y, m - 1))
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
    sep = text.find("---------------------------------------------")
    body = text[sep:] if sep >= 0 else text

    grid = [[[[None for _ in range(n_x)] for _ in range(n_y)] for _ in range(n_z)] for _ in range(n_t)]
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
    dds_url = f"{BASE_OPENDAP}/{var_nc_name}.{year}.nc.dds"
    dds = fetch_text(dds_url)
    m = re.search(r"\[time\s*=\s*(\d+)\]", dds)
    return int(m.group(1)) if m else 12


# ==============================================================================
# DERIVED DEPTH HORIZONS (MLD, Thermocline, CCD, Lysocline, OMZ)
# ==============================================================================
def approx_sigma_theta(t: float, s: float) -> float:
    """Simplified UNESCO-style potential density anomaly (kg/m³) at 1 atm."""
    rho0 = (
        999.842594
        + 6.793952e-2 * t
        - 9.095290e-3 * (t ** 2)
        + 1.001685e-4 * (t ** 3)
        - 1.120083e-6 * (t ** 4)
        + 6.536332e-9 * (t ** 5)
    )
    A = (
        8.24493e-1
        - 4.0899e-3 * t
        + 7.6438e-5 * (t ** 2)
        - 8.2467e-7 * (t ** 3)
        + 5.3875e-9 * (t ** 4)
    )
    B = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * (t ** 2)
    C = 4.8314e-4
    return (rho0 + A * s + B * (s ** 1.5) + C * (s ** 2)) - 1000.0


def compute_mld(z_list, t_list, s_list, ref_depth=10.0, delta_sigma=0.03):
    """Mixed Layer Depth (m) where σ_θ(z) >= σ_θ(10m) + 0.03 kg/m³."""
    pairs = []
    for z, t, s in zip(z_list, t_list, s_list):
        if t is not None and s is not None:
            pairs.append((z, approx_sigma_theta(t, s)))
    if len(pairs) < 2:
        return None

    # Find reference density nearest to 10 m
    ref_z, ref_sig = min(pairs, key=lambda p: abs(p[0] - ref_depth))
    threshold = ref_sig + delta_sigma

    for i in range(1, len(pairs)):
        z0, sig0 = pairs[i - 1]
        z1, sig1 = pairs[i]
        if z1 <= ref_z:
            continue
        if sig1 >= threshold:
            if abs(sig1 - sig0) > 1e-6 and sig0 < threshold:
                frac = (threshold - sig0) / (sig1 - sig0)
                return round(z0 + frac * (z1 - z0), 1)
            return round(z1, 1)
    return round(pairs[-1][0], 1)


def compute_thermocline(z_list, t_list, max_depth=1500.0):
    """Depth (m) of maximum vertical temperature gradient |dT/dz|."""
    pairs = [(z, t) for z, t in zip(z_list, t_list) if t is not None and z <= max_depth]
    if len(pairs) < 2:
        return None
    best_grad = -1.0
    best_z = None
    for i in range(len(pairs) - 1):
        z0, t0 = pairs[i]
        z1, t1 = pairs[i + 1]
        dz = z1 - z0
        if dz <= 0:
            continue
        grad = abs((t1 - t0) / dz)
        if grad > best_grad:
            best_grad = grad
            best_z = 0.5 * (z0 + z1)
    return round(best_z, 1) if best_z is not None else None


def classify_basin(lat: float, lon_0_360: float) -> str:
    """Coarse ocean basin classifier for BGC depth parameterizations."""
    lon = lon_0_360 - 360.0 if lon_0_360 > 180.0 else lon_0_360
    if lat <= -50.0:
        return "southern"
    if lat >= 65.0:
        return "arctic"
    if 20.0 <= lon <= 147.0 and lat <= 30.0:
        return "indian"
    if (-100.0 <= lon <= 20.0 and lat >= -50.0) or (lon <= -70.0 and lat >= 10.0):
        return "atlantic"
    return "pacific"


def compute_bgc_horizons(lat: float, lon_0_360: float):
    """
    Regional climatological parameterizations (in meters) for:
      - CCD (Carbonate Compensation Depth)
      - Lysocline
      - OMZ (Oxygen Minimum Zone core depth)
    """
    basin = classify_basin(lat, lon_0_360)
    abs_lat = abs(lat)

    if basin == "atlantic":
        ccd = 5000.0 - 400.0 * math.exp(-((abs_lat - 10.0) / 18.0) ** 2) - 500.0 * max(0.0, (abs_lat - 45.0) / 30.0)
        lyso = ccd - 950.0
        omz = 400.0 + 350.0 * math.exp(-((abs_lat) / 25.0) ** 2)
    elif basin == "indian":
        ccd = 4600.0 - 500.0 * max(0.0, (abs_lat - 25.0) / 30.0)
        lyso = ccd - 800.0
        omz = 350.0 + 500.0 * math.exp(-((abs_lat - 10.0) / 20.0) ** 2)
    elif basin == "southern":
        ccd = 3800.0 - 600.0 * max(0.0, (abs_lat - 50.0) / 25.0)
        lyso = ccd - 700.0
        omz = 800.0
    elif basin == "arctic":
        ccd = 3000.0
        lyso = 2300.0
        omz = 350.0
    else:  # Pacific (oldest deep water -> shallowest CCD, strong OMZ)
        equatorial_deepening = 500.0 * math.exp(-((lat) / 10.0) ** 2)
        north_shoaling = 700.0 * max(0.0, (lat - 15.0) / 45.0)
        ccd = 4300.0 + equatorial_deepening - north_shoaling
        lyso = ccd - 800.0
        omz = 350.0 + 550.0 * math.exp(-((abs_lat - 12.0) / 22.0) ** 2)

    return {
        "ccd": round(max(1500.0, ccd)),
        "lysocline": round(max(1000.0, lyso)),
        "omz": round(max(150.0, omz)),
    }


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
                            if v_key == "temp" and val > 150.0:
                                val -= 273.15
                            elif v_key == "salt" and 0.0 < val < 1.0:
                                val *= 1000.0
                            elif v_key == "dzdt":
                                val *= 1000.0
                            sums[v_key][zi][yi][xi] += val
                            cnts[v_key][zi][yi][xi] += 1

        if year_any_fetched:
            total_months_fetched += len(requested_months)

    if total_months_fetched == 0:
        print("Error: No monthly slices were downloaded. Check date range or network connection.", file=sys.stderr)
        sys.exit(1)

    cells = {}
    for yi in range(n_y):
        lat_val = GODAS_LATS[lat_indices[yi]]
        for xi in range(n_x):
            lon_val = GODAS_LONS[lon_indices[xi]]
            valid_levels = []
            for zi in range(n_z):
                if cnts["temp"][zi][yi][xi] > 0 or cnts["salt"][zi][yi][xi] > 0:
                    valid_levels.append(zi)
            if len(valid_levels) < 2:
                continue

            z_vals = [GODAS_LEVELS[dep_indices[zi]] for zi in valid_levels]
            col = {"z": z_vals}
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

            # Compute & attach depth horizons
            bgc = compute_bgc_horizons(lat_val, lon_val)
            horizons = {
                "mld": compute_mld(z_vals, col.get("temp", []), col.get("salt", [])),
                "thermocline": compute_thermocline(z_vals, col.get("temp", [])),
                "omz": bgc["omz"],
                "lysocline": bgc["lysocline"],
                "ccd": bgc["ccd"],
            }
            col["horizons"] = horizons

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

    print(f"Saved {len(cells):,} ocean water columns (with horizons) to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()