#!/usr/bin/env python3
"""
NOAA PSL GODAS Per-Year Monthly Cache Builder for OpenSpace Ocean Profile Navigator.

Downloads monthly global 3D ocean profiles (Temperature, Salinity, Zonal/Meridional/
Vertical Currents) from NOAA PSL's THREDDS OPeNDAP server, saves one JSON file per
year into `./godas_cache/godas_YYYY.json`, and skips years that already exist so
downloads can be safely stopped and resumed.

Updates `./godas_cache/manifest.json` after each year so GitHub Pages / the webpanel
knows which year & pentad files are available.

Usage:
    pip install tqdm
    python3 fetch_godas_cache.py
"""

import json
import math
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ==============================================================================
# USER CONFIGURATION
# ==============================================================================
START_YEAR = 1979
END_YEAR   = 2026

CACHE_DIR = "godas_cache"
SKIP_EXISTING = True  # Set False to overwrite existing godas_YYYY.json files

LAT_STRIDE = 6
LON_STRIDE = 2
DEPTH_STRIDE = 1

VARIABLES = {
    "temp": "pottmp",  # Potential temperature (K -> °C)
    "salt": "salt",    # Salinity (kg/kg -> PSU)
    "ucur": "ucur",    # Zonal current (m/s)
    "vcur": "vcur",    # Meridional current (m/s)
    "dzdt": "dzdt",    # Geometric vertical velocity (m/s -> mm/s)
}

INCLUDE_CURRENTS = True
REQUEST_DELAY_SEC = 0.4  # Polite pause between OPeNDAP requests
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


def log(msg: str):
    if HAS_TQDM:
        tqdm.write(msg)
    else:
        print(msg, flush=True)


def iter_with_progress(iterable, desc="", total=None, unit="it", leave=True):
    if HAS_TQDM:
        return tqdm(iterable, desc=desc, total=total, unit=unit, leave=leave)
    return iterable


def fetch_text(url: str, retries: int = 3) -> str:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OpenSpace-GODAS-Cache/2.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            if attempt == retries:
                raise
            log(f"  [retry {attempt}/{retries}] {exc}")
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
        preview = "\n".join(body.splitlines()[:10])
        raise RuntimeError(f"OPeNDAP ASCII parser matched 0 rows. Preview:\n{preview}")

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
    pairs = []
    for z, t, s in zip(z_list, t_list, s_list):
        if t is not None and s is not None:
            pairs.append((z, approx_sigma_theta(t, s)))
    if len(pairs) < 2:
        return None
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
    pairs = [(z, t) for z, t in zip(z_list, t_list) if t is not None and z <= max_depth]
    if len(pairs) < 2:
        return None
    best_grad, best_z = -1.0, None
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
    else:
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


def update_manifest():
    """Scan CACHE_DIR and write manifest.json listing available yearly, monthly & pentad files."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    years = {}
    months = {}
    pentads = {}

    for fname in sorted(os.listdir(CACHE_DIR)):
        if not fname.endswith(".json") or fname == "manifest.json":
            continue
        m_yr = re.match(r"^godas_(\d{4})\.json$", fname)
        if m_yr:
            years[m_yr.group(1)] = fname
            continue
        m_mo = re.match(r"^godas_(\d{4})_(\d{2})\.json$", fname)
        if m_mo:
            months[f"{m_mo.group(1)}-{m_mo.group(2)}"] = fname
            continue
        m_pt = re.match(r"^godas_pentad_(\d{4})_(\d{2})\.json$", fname)
        if m_pt:
            pentads[f"{m_pt.group(1)}-{m_pt.group(2)}"] = fname

    manifest = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "years": years,
        "months": months,
        "pentads": pentads,
    }
    manifest_path = os.path.join(CACHE_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as out:
        json.dump(manifest, out, indent=2)


def build_year_as_months(year: int, active_vars, lat_indices, lon_indices, dep_indices, bgc_cache):
    n_z, n_y, n_x = len(dep_indices), len(lat_indices), len(lon_indices)
    z_end, y_end, x_end = dep_indices[-1], lat_indices[-1], lon_indices[-1]

    cubes = {}
    max_months = 0

    var_iter = iter_with_progress(active_vars, desc=f"  {year} vars", unit="var", leave=False)
    for v_key in var_iter:
        nc_var = VARIABLES[v_key]
        try:
            avail_steps = get_available_time_steps(nc_var, year)
        except Exception as exc:
            log(f"  [warn] {nc_var}.{year}.nc DDS failed ({exc}); skipping var.")
            continue

        if avail_steps <= 0:
            continue
        max_months = max(max_months, avail_steps)
        t_end = avail_steps - 1

        slice_expr = (
            f"{nc_var}[0:1:{t_end}]"
            f"[0:{DEPTH_STRIDE}:{z_end}]"
            f"[0:{LAT_STRIDE}:{y_end}]"
            f"[0:{LON_STRIDE}:{x_end}]"
        )
        url = f"{BASE_OPENDAP}/{nc_var}.{year}.nc.ascii?{slice_expr}"
        try:
            ascii_data = fetch_text(url)
        except Exception as exc:
            log(f"  [warn] {nc_var}.{year}.nc fetch failed ({exc}); skipping var.")
            continue

        if ascii_data.lstrip().startswith("Error {"):
            log(f"  [warn] OPeNDAP error for {nc_var}.{year}.nc: {ascii_data[:180].strip()}")
            continue

        cubes[v_key] = parse_opendap_4d_ascii(ascii_data, avail_steps, n_z, n_y, n_x)
        if REQUEST_DELAY_SEC > 0:
            time.sleep(REQUEST_DELAY_SEC)

    if not cubes or max_months == 0:
        return 0, 0

    built_count = 0
    skipped_count = 0
    base_meta = {
        "source": "NOAA PSL GODAS Monthly",
        "time_mode": "monthly",
        "year": year,
        "lats": [round(GODAS_LATS[i], 4) for i in lat_indices],
        "lons": [round(GODAS_LONS[i], 4) for i in lon_indices],
        "levels": [GODAS_LEVELS[i] for i in dep_indices],
    }

    for m0 in iter_with_progress(range(max_months), desc=f"  {year} build", unit="mo", leave=False):
        month_num = m0 + 1
        out_path = os.path.join(CACHE_DIR, f"godas_{year:04d}_{month_num:02d}.json")
        if SKIP_EXISTING and os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
            skipped_count += 1
            continue

        date_key = f"{year:04d}-{month_num:02d}-01"
        cells = {}

        for yi in range(n_y):
            for xi in range(n_x):
                valid_levels = []
                for zi in range(n_z):
                    t_cube = cubes.get("temp")
                    s_cube = cubes.get("salt")
                    t_ok = t_cube and m0 < len(t_cube) and t_cube[m0][zi][yi][xi] is not None
                    s_ok = s_cube and m0 < len(s_cube) and s_cube[m0][zi][yi][xi] is not None
                    if t_ok or s_ok:
                        valid_levels.append(zi)
                if len(valid_levels) < 2:
                    continue

                z_vals = [GODAS_LEVELS[dep_indices[zi]] for zi in valid_levels]
                col = {"z": z_vals}
                for v_key in active_vars:
                    cube = cubes.get(v_key)
                    arr = []
                    for zi in valid_levels:
                        val = cube[m0][zi][yi][xi] if (cube and m0 < len(cube)) else None
                        if val is not None:
                            if v_key == "temp" and val > 150.0:
                                val -= 273.15
                            elif v_key == "salt" and 0.0 < val < 1.0:
                                val *= 1000.0
                            elif v_key == "dzdt":
                                val *= 1000.0
                            digits = 4 if v_key in ("ucur", "vcur", "dzdt") else 2
                            arr.append(round(val, digits))
                        else:
                            arr.append(None)
                    col[v_key] = arr

                bgc = bgc_cache[(yi, xi)]
                col["horizons"] = {
                    "mld": compute_mld(z_vals, col.get("temp", []), col.get("salt", [])),
                    "thermocline": compute_thermocline(z_vals, col.get("temp", [])),
                    "omz": bgc["omz"],
                    "lysocline": bgc["lysocline"],
                    "ccd": bgc["ccd"],
                }
                cells[f"{yi}_{xi}"] = col

        month_payload = {
            "meta": {
                **base_meta,
                "month": month_num,
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "snapshots": {date_key: cells},
        }
        with open(out_path, "w", encoding="utf-8") as out:
            json.dump(month_payload, out, separators=(",", ":"))
        built_count += 1

    return built_count, skipped_count


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not HAS_TQDM:
        print("Note: install tqdm (`pip install tqdm`) for progress bars.", flush=True)

    lat_indices = list(range(0, len(GODAS_LATS), LAT_STRIDE))
    lon_indices = list(range(0, len(GODAS_LONS), LON_STRIDE))
    dep_indices = list(range(0, len(GODAS_LEVELS), DEPTH_STRIDE))
    active_vars = ["temp", "salt"] + (["ucur", "vcur", "dzdt"] if INCLUDE_CURRENTS else [])

    bgc_cache = {
        (yi, xi): compute_bgc_horizons(GODAS_LATS[lat_indices[yi]], GODAS_LONS[lon_indices[xi]])
        for yi in range(len(lat_indices))
        for xi in range(len(lon_indices))
    }

    years = list(range(START_YEAR, END_YEAR + 1))
    log(f"Building NOAA GODAS per-month cache ({START_YEAR}–{END_YEAR}) in ./{CACHE_DIR}/")
    log(f"Grid: {len(lat_indices)} lats x {len(lon_indices)} lons x {len(dep_indices)} depths | Vars: {', '.join(active_vars)}")

    total_skipped = 0
    total_built = 0
    failed_years = 0

    for year in iter_with_progress(years, desc="Years", unit="yr"):
        if SKIP_EXISTING and all(
            os.path.exists(os.path.join(CACHE_DIR, f"godas_{year:04d}_{m:02d}.json"))
            and os.path.getsize(os.path.join(CACHE_DIR, f"godas_{year:04d}_{m:02d}.json")) > 1024
            for m in range(1, 13)
        ):
            total_skipped += 12
            log(f"[skip] {year}: all 12 monthly files already exist")
            continue

        t0 = time.time()
        built, skipped = build_year_as_months(year, active_vars, lat_indices, lon_indices, dep_indices, bgc_cache)
        if built == 0 and skipped == 0:
            failed_years += 1
            log(f"[fail] {year}: no data downloaded.")
            continue

        total_built += built
        total_skipped += skipped
        log(f"[done] {year}: built {built} month(s), skipped {skipped} in {time.time() - t0:.1f}s")
        update_manifest()

    update_manifest()
    log(f"\nFinished! Months built: {total_built} | Months skipped: {total_skipped} | Failed years: {failed_years}")
    log(f"Manifest updated at ./{CACHE_DIR}/manifest.json")


if __name__ == "__main__":
    main()
