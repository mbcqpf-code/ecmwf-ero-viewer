import io
import json
import os
import re
import shutil
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import distance_transform_edt
import shapefile
from shapely.geometry import shape as shapely_shape
from shapely.ops import unary_union
from urllib3.util.retry import Retry

try:
    from shapely import contains_xy as _contains_xy
except ImportError:
    from shapely.vectorized import contains as _contains_xy

# ==========================================
# 1. CONFIGURATION & GUARDRAILS
# ==========================================
ARCHIVE_DIR     = Path("docs/archive")
CASES_DIR       = ARCHIVE_DIR / "cases"
PENDING_DIR     = Path("data/archive_pending")
MANIFEST_JSON   = ARCHIVE_DIR / "archive_manifest.json"
MANIFEST_JS     = ARCHIVE_DIR / "archive_manifest.js"

MAX_ARCHIVE_MB  = 650.0   # Hard auto-prune ceiling well inside GitHub Pages 1 GB limit
USE_LOSSLESS    = True    # Pixel-exact lossless WebP matching Cell 2
SETTLE_HOURS    = 36      # Wait 36h past 12Z valid_end so Erickson UFVS LSRs & ST4 settle
PENDING_KEEP_D  = 14      # Delete raw pending .npz files once >14 days old

# Option 2 active SLGT+ selection criteria (identical to Cell 1)
MIN_ML_PEAK_PROB = 0.15
MIN_WPC_PROB     = 0.15
MIN_HI_OBS_CELLS = 15

UFVS_BASE_URL = "https://ftp-wpc.ncep.noaa.gov/erickson/FFaIR/UFVS/"
WPC_BASE_URL  = "https://www.wpc.ncep.noaa.gov/archives/ero"
PROXY_NAMES   = ["LSRFLASH", "ST4gFFG", "ST4gARI", "LSRREG", "USGS"]
DAY_PREFIX    = {1: "94e", 2: "98e", 3: "99e", 4: "d4", 5: "d5"}
FLOAT_RE      = re.compile(r"[-+]?\d+(?:\.\d+)?")

REGIONS = [
    ("WC", (32, 49), (-125, -117)),
    ("SW", (28, 42), (-117, -104)),
    ("MW", (42, 49), (-117, -104)),
    ("NP", (38, 49), (-104, -85)),
    ("SP", (24, 38), (-104, -90)),
    ("SE", (24, 38), (-90,  -75)),
    ("NE", (38, 49), (-85,  -66)),
]

# Exact fixed canvas matching Cell 2 (880 x 638 px)
PROJ            = ccrs.LambertConformal(central_longitude=-97.5, central_latitude=38.5)
MAP_EXTENT      = [-120.0, -72.0, 22.0, 50.0]
FIG_SIZE        = (8.0, 5.8)
FIG_DPI         = 110
SUBPLOT_MARGINS = dict(left=0.015, right=0.985, top=0.915, bottom=0.115)
CBAR_RECT       = [0.10, 0.055, 0.80, 0.028]

ERO_LEVELS = [5, 15, 25, 40, 55, 70, 100]
ERO_COLORS = ["#6eca47", "#feff45", "#eea92e", "#e43316", "#94342d", "#e533f9"]
ERO_CMAP   = mcolors.ListedColormap(ERO_COLORS)
ERO_NORM   = mcolors.BoundaryNorm(ERO_LEVELS, 6)

WPC_LEVELS = [5, 15, 40, 70, 100]
WPC_COLORS = ["#6eca47", "#feff45", "#e43316", "#e533f9"]
WPC_CMAP   = mcolors.ListedColormap(WPC_COLORS)
WPC_NORM   = mcolors.BoundaryNorm(WPC_LEVELS, 4)

OBS_LEVELS = [0.5, 1.5, 2.5, 3.5, 4.5]
OBS_COLORS = ["#bfdbfe", "#60a5fa", "#1d4ed8", "#dc2626"]
OBS_CMAP   = mcolors.ListedColormap(OBS_COLORS)
OBS_NORM   = mcolors.BoundaryNorm(OBS_LEVELS, 4)

TIER_LOW = np.array([0.00, 0.05, 0.15, 0.40, 0.70], dtype=np.float32)


def make_http():
    s = requests.Session()
    retry = Retry(
        total=5, connect=3, read=3, status=5,
        backoff_factor=1.0, status_forcelist=[408, 429, 500, 502, 503, 504],
    )
    s.mount("https://", HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=retry))
    s.headers.update({"User-Agent": "ECMWF-ERO-AutoArchiver/4.0"})
    return s


HTTP = make_http()


# ==========================================
# 2. GEOMETRY, UFVS & WPC 09Z FETCHERS
# ==========================================
def build_conus_grid():
    lats = np.arange(50.0, 23.99, -0.25, dtype=np.float32)
    lons = np.arange(-125.0, -65.99, 0.25, dtype=np.float32)
    lon_2d, lat_2d = np.meshgrid(lons, lats)
    shp_path = shpreader.natural_earth(resolution="50m", category="cultural", name="admin_0_countries")
    us_geoms, non_us_geoms = [], []
    for rec in shpreader.Reader(shp_path).records():
        if rec.attributes.get("ISO_A3") == "USA" or rec.attributes.get("ADMIN") == "United States of America":
            us_geoms.append(rec.geometry)
        else:
            non_us_geoms.append(rec.geometry)
    conus_mask = _contains_xy(unary_union(us_geoms), lon_2d, lat_2d) & (lat_2d >= 25.0) & (lat_2d <= 49.75)
    return lats, lons, lon_2d, lat_2d, conus_mask, non_us_geoms


def parse_ufvs_txt_points(text):
    pts = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        nums = [float(x) for x in FLOAT_RE.findall(ln)]
        if len(nums) < 2:
            continue
        lat_v = lon_v = None
        for v in nums:
            if lat_v is None and 18.0 <= v <= 56.0:
                lat_v = v
            elif lon_v is None and (-135.0 <= v <= -60.0):
                lon_v = v
            elif lon_v is None and (225.0 <= v <= 300.0):
                lon_v = v - 360.0
        if lat_v is not None and lon_v is not None:
            pts.append((lat_v, lon_v))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.array(pts, dtype=np.float64)


def fetch_ufvs_bitmask_day(end_ymd, lat_rad, lon_rad, conus_mask):
    """Fetches all 5 Erickson UFVS 12Z-12Z proxy files for valid_end = end_ymd; returns 1D land uint8 or None."""
    end_dt = datetime.strptime(end_ymd, "%Y%m%d")
    beg_ymd = (end_dt - timedelta(days=1)).strftime("%Y%m%d")
    bm_2d = np.zeros(lat_rad.shape, dtype=np.uint8)
    R = 6371.0

    for b_idx, pname in enumerate(PROXY_NAMES):
        url = f"{UFVS_BASE_URL}{pname}_s{beg_ymd}12_e{end_ymd}12.txt"
        r = HTTP.get(url, timeout=20)
        if r.status_code != 200:
            print(f"  [UFVS] Missing {pname} for {end_ymd} (HTTP {r.status_code}); waiting for next run.")
            return None
        pts = parse_ufvs_txt_points(r.text)
        if len(pts) == 0:
            continue
        hit = np.zeros(lat_rad.shape, dtype=bool)
        for i0 in range(0, len(pts), 256):
            chunk = pts[i0:i0 + 256]
            p_lat = np.deg2rad(chunk[:, 0])[:, None, None]
            p_lon = np.deg2rad(chunk[:, 1])[:, None, None]
            dlat = lat_rad[None, :, :] - p_lat
            dlon = lon_rad[None, :, :] - p_lon
            a = np.sin(dlat * 0.5) ** 2 + np.cos(p_lat) * np.cos(lat_rad[None, :, :]) * np.sin(dlon * 0.5) ** 2
            dist = 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
            hit |= (dist <= 40.0).any(axis=0)
        bm_2d[hit & conus_mask] |= np.uint8(1 << b_idx)

    return bm_2d[conus_mask].astype(np.uint8)


def parse_wpc_category(props):
    pref_keys = ["OUTLOOK", "CATEGORY", "CAT", "RISK", "LABEL", "NAME", "PROB", "DN", "SIGNIF", "LEVEL"]
    vals = []
    for pk in pref_keys:
        for k, v in props.items():
            if k.upper() == pk:
                vals.append(str(v).strip().upper())
    if not vals:
        vals = [str(v).strip().upper() for v in props.values()]
    for s in vals:
        if not s or s in ("NONE", "NULL", "NO RISK", "0", "0%", "TSTM"):
            continue
        if "HIGH" in s or s in ("HI", "4", "70", "70%", "0.7", "0.70"):
            return 0.70
        if "MDT" in s or "MOD" in s or s in ("3", "40", "40%", "0.4", "0.40"):
            return 0.40
        if "SLGT" in s or "SLIGHT" in s or "SLGHT" in s or s in ("2", "15", "15%", "0.15"):
            return 0.15
        if "MRGL" in s or "MARG" in s or s in ("1", "5", "5%", "0.05"):
            return 0.05
    return 0.0


def fetch_wpc_09z_for_valid(end_ymd, land_lons, land_lats):
    """Fetches & rasterizes all 5 WPC 09Z shapefiles (Day 1..5) targeting valid_end = end_ymd."""
    v_end = datetime.strptime(end_ymd, "%Y%m%d")
    out = {}
    n_land = len(land_lons)

    for ld, pref in DAY_PREFIX.items():
        issue_ymd = (v_end - timedelta(days=ld)).strftime("%Y%m%d")
        url = f"{WPC_BASE_URL}/{issue_ymd}/shp_{pref}_{issue_ymd}09.zip"
        r = HTTP.get(url, timeout=20)
        if r.status_code != 200 or len(r.content) < 100:
            print(f"  [WPC] Missing Day {ld} 09Z zip ({url}: HTTP {r.status_code}); waiting.")
            return None
        arr = np.zeros(n_land, dtype=np.float32)
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            names = zf.namelist()
            shp_n = next((n for n in names if n.lower().endswith(".shp")), None)
            dbf_n = next((n for n in names if n.lower().endswith(".dbf")), None)
            shx_n = next((n for n in names if n.lower().endswith(".shx")), None)
            if shp_n and dbf_n:
                sf = shapefile.Reader(
                    shp=io.BytesIO(zf.read(shp_n)),
                    dbf=io.BytesIO(zf.read(dbf_n)),
                    shx=io.BytesIO(zf.read(shx_n)) if shx_n else None,
                )
                fields = [f[0] for f in sf.fields[1:]]
                for sr in sf.iterShapeRecords():
                    prob = parse_wpc_category({k: v for k, v in zip(fields, sr.record)})
                    if prob <= 0.0 or sr.shape.shapeType == shapefile.NULL:
                        continue
                    geom = shapely_shape(sr.shape.__geo_interface__)
                    if geom.is_empty:
                        continue
                    if not geom.is_valid:
                        geom = geom.buffer(0)
                    minx, miny, maxx, maxy = geom.bounds
                    bm = (land_lons >= minx) & (land_lons <= maxx) & (land_lats >= miny) & (land_lats <= maxy)
                    if not bm.any():
                        continue
                    idx = np.where(bm)[0]
                    inside = _contains_xy(geom, land_lons[idx], land_lats[idx])
                    if inside.any():
                        arr[idx[inside]] = np.maximum(arr[idx[inside]], prob)
        out[ld] = arr
    return out


# ==========================================
# 3. METRICS & LOSSLESS WEBP RENDERER
# ==========================================
def discretize_lower(arr, is_wpc=False):
    eps = 0.005 if is_wpc else 0.0
    t = np.zeros(arr.shape, dtype=np.int8)
    t[arr >= (0.05 - eps)] = 1
    t[arr >= (0.15 - eps)] = 2
    t[arr >= (0.40 - eps)] = 3
    t[arr >= (0.70 - eps)] = 4
    return TIER_LOW[t]


def bss_day(y_t, p_f, min_bs_ref=2.5e-4):
    bs_ref = float(np.mean((y_t.mean() - y_t) ** 2))
    if bs_ref < min_bs_ref:
        return None
    return 1.0 - float(np.mean((p_f - y_t) ** 2)) / bs_ref


def csi_day(y_bin, p_f, th=0.15, is_wpc=False):
    eps = 0.005 if is_wpc else 0.0
    f = p_f >= (th - eps)
    o = y_bin >= 0.5
    h = int((f & o).sum())
    d = h + int((f & ~o).sum()) + int((~f & o).sum())
    return (h / d) if d > 0 else None


def bits_to_ysoft(bt):
    y = np.zeros(bt.shape, dtype=np.float32)
    y = np.where(((bt & 8) > 0) | ((bt & 16) > 0), 0.25, y)
    y = np.where(((bt & 2) > 0) | ((bt & 4) > 0),  0.45, y)
    y = np.where(((bt & 2) > 0) & ((bt & 4) > 0),  0.80, y)
    y = np.where((bt & 1) > 0,                     1.00, y)
    return y


def bits_to_tier(bt):
    t = np.zeros(bt.shape, dtype=np.float32)
    t = np.where(((bt & 8) > 0) | ((bt & 16) > 0), 1.0, t)
    t = np.where(((bt & 2) > 0) | ((bt & 4) > 0),  2.0, t)
    t = np.where(((bt & 2) > 0) & ((bt & 4) > 0),  3.0, t)
    t = np.where((bt & 1) > 0,                     4.0, t)
    return t


def month_to_season(mo):
    return "DJF" if mo in (12, 1, 2) else ("MAM" if mo in (3, 4, 5) else ("JJA" if mo in (6, 7, 8) else "SON"))


def save_webp(fig, out_path, transparent=False):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=transparent)
    buf.seek(0)
    with Image.open(buf) as im:
        img_out = im.convert("RGBA") if transparent else im.convert("RGB")
        if USE_LOSSLESS:
            img_out.save(out_path, format="WEBP", lossless=True, method=6)
        else:
            img_out.save(out_path, format="WEBP", quality=92, method=6)


def make_base_map_fig(mode, non_us_geoms):
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.set_facecolor("#eef2f5")
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f8f9fa", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eef2f5", edgecolor="none", zorder=4)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#eef2f5", edgecolor="#94a3b8", linewidth=0.4, zorder=4)
    ax.add_geometries(non_us_geoms, crs=ccrs.PlateCarree(), facecolor="#eceef1", edgecolor="#9ca3af", linewidth=0.4, zorder=4)
    ax.add_feature(cfeature.STATES.with_scale("50m"), facecolor="none", edgecolor="#666666", linewidth=0.4, linestyle=":", zorder=5)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), facecolor="none", edgecolor="#333333", linewidth=0.75, zorder=6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), facecolor="none", edgecolor="#333333", linewidth=0.80, zorder=6)

    if mode == "ml":
        cax = fig.add_axes(CBAR_RECT)
        sm = plt.cm.ScalarMappable(cmap=ERO_CMAP, norm=ERO_NORM); sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ERO_LEVELS, spacing="uniform", drawedges=True)
        cb.ax.set_xticklabels([f"{v}%" for v in ERO_LEVELS], fontsize=8.2, fontweight="bold")
        cb.outline.set_linewidth(0.8); cb.dividers.set_color("#333"); cb.dividers.set_linewidth(0.6)
        for xp, lbl in [(0.5/6, "MRGL"), (2.0/6, "SLGT"), (4.0/6, "MDT"), (5.5/6, "HIGH")]:
            cb.ax.text(xp, 1.18, lbl, transform=cb.ax.transAxes, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111")
    elif mode == "wpc":
        cax = fig.add_axes(CBAR_RECT)
        sm = plt.cm.ScalarMappable(cmap=WPC_CMAP, norm=WPC_NORM); sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=WPC_LEVELS, spacing="uniform", drawedges=True)
        cb.ax.set_xticklabels(["5%", "15%", "40%", "70%", "100%"], fontsize=8.2, fontweight="bold")
        cb.outline.set_linewidth(0.8); cb.dividers.set_color("#333"); cb.dividers.set_linewidth(0.6)
        for xp, lbl in [(0.125, "MRGL"), (0.375, "SLGT"), (0.625, "MDT"), (0.875, "HIGH")]:
            cb.ax.text(xp, 1.18, lbl, transform=cb.ax.transAxes, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111")
    elif mode == "obs":
        handles = [
            mpatches.Patch(facecolor="#dc2626", edgecolor="#7f1d1d", label="Flash LSR (1.00)"),
            mpatches.Patch(facecolor="#1d4ed8", edgecolor="#1e3a8a", label="Dual FFG&ARI (0.80)"),
            mpatches.Patch(facecolor="#60a5fa", edgecolor="#2563eb", label="FFG or ARI (0.45)"),
            mpatches.Patch(facecolor="#bfdbfe", edgecolor="#60a5fa", label="Flood/USGS (0.25)"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4, frameon=True, fontsize=7.5, handlelength=1.2, columnspacing=0.9)

    fig.subplots_adjust(**SUBPLOT_MARGINS)
    return fig, ax


def dir_size_mb(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / (1024 * 1024)


# ==========================================
# 4. MAIN AUTO-ARCHIVER ENGINE
# ==========================================
def run_archive_updater():
    if not MANIFEST_JSON.exists() or not PENDING_DIR.exists():
        print("[Auto-Archiver] Archive manifest or data/archive_pending/ not present; skipping.")
        return

    manifest = json.loads(MANIFEST_JSON.read_text())
    existing_cases = manifest.get("cases", [])
    existing_ids = {c["valid_ymd"] for c in existing_cases}
    checked_quiet = set(manifest.get("checked_quiet_dates", []))

    preds_by_vl = {}
    candidate_valids = set()
    for npz_fp in sorted(PENDING_DIR.glob("pred_*.npz")):
        try:
            z = np.load(npz_fp, allow_pickle=False)
            ind = str(z["init_date"])
            for j in range(len(z["lead_days"])):
                ld = int(z["lead_days"][j])
                vd = str(z["valid_dates"][j])
                preds_by_vl[(vd, ld)] = (z["v3_sm"][j].astype(np.float32), z["v4_sm"][j].astype(np.float32), ind)
                candidate_valids.add(vd)
        except Exception as e:
            print(f"  [Pending] Skipping corrupt {npz_fp.name}: {e}")

    now_utc = datetime.now(timezone.utc)
    ready_valids = []
    for vd in sorted(candidate_valids):
        if vd in existing_ids or vd in checked_quiet:
            continue
        v_end_utc = datetime.strptime(vd, "%Y%m%d").replace(hour=12, tzinfo=timezone.utc)
        if now_utc < v_end_utc + timedelta(hours=SETTLE_HOURS):
            continue
        if all((vd, ld) in preds_by_vl for ld in range(1, 6)):
            ready_valids.append(vd)

    # Prune old pending .npz caches (> PENDING_KEEP_D days past init)
    cutoff_init = (now_utc - timedelta(days=PENDING_KEEP_D)).strftime("%Y%m%d")
    for npz_fp in list(PENDING_DIR.glob("pred_*.npz")):
        stem_ymd = npz_fp.stem.replace("pred_", "")[:8]
        if len(stem_ymd) == 8 and stem_ymd.isdigit() and stem_ymd < cutoff_init:
            npz_fp.unlink(missing_ok=True)

    if not ready_valids:
        print("[Auto-Archiver] No new settled 5-day events pending.")
        return

    print(f"[Auto-Archiver] Evaluating {len(ready_valids)} newly settled valid date(s): {ready_valids}")
    lats, lons, lon_2d, lat_2d, conus_mask, non_us_geoms = build_conus_grid()
    lat_rad = np.deg2rad(lat_2d.astype(np.float64))
    lon_rad = np.deg2rad(lon_2d.astype(np.float64))
    land_lats = lat_2d[conus_mask].astype(np.float64)
    land_lons = lon_2d[conus_mask].astype(np.float64)

    reg_masks = {
        code: (land_lats >= la0) & (land_lats <= la1) & (land_lons >= lo0) & (land_lons <= lo1)
        for code, (la0, la1), (lo0, lo1) in REGIONS
    }
    bleed_dist, (bleed_iy, bleed_ix) = distance_transform_edt(~conus_mask, return_indices=True)
    bleed_ok = bleed_dist <= 2.2

    def unpack_bleed(v1d):
        g = np.zeros(conus_mask.shape, dtype=np.float32)
        g[conus_mask] = v1d
        return np.where(bleed_ok, g[bleed_iy, bleed_ix], 0.0)

    def clear_arts(arts):
        for a in arts:
            try:
                a.remove()
            except Exception:
                for c in list(getattr(a, "collections", [])):
                    c.remove()
        arts.clear()

    fig_ml = fig_wpc = fig_obs = fig_ov = None
    ax_ml = ax_wpc = ax_obs = ax_ov = None
    dyn_ml, dyn_wpc, dyn_obs, dyn_ov = [], [], [], []
    added_count = 0
    quiet_changed = False

    for vd in ready_valids:
        bt = fetch_ufvs_bitmask_day(vd, lat_rad, lon_rad, conus_mask)
        if bt is None:
            continue
        wpc_by_ld = fetch_wpc_09z_for_valid(vd, land_lons, land_lats)
        if wpc_by_ld is None:
            continue

        ys = bits_to_ysoft(bt)
        yhi = (((bt & 1) > 0) | (((bt & 2) > 0) & ((bt & 4) > 0))).astype(np.float32)
        n_lsrf = int(((bt & 1) > 0).sum())
        n_hi = int(yhi.sum())
        n_any = int((bt > 0).sum())

        ml_max = max(max(float(preds_by_vl[(vd, ld)][0].max()), float(preds_by_vl[(vd, ld)][1].max())) for ld in range(1, 6))
        wpc_max = max(float(wpc_by_ld[ld].max()) for ld in range(1, 6))

        if not ((wpc_max >= MIN_WPC_PROB) or (ml_max >= MIN_ML_PEAK_PROB) or (n_hi >= MIN_HI_OBS_CELLS)):
            print(f"  [Quiet] {vd}: below SLGT+ threshold (ml={ml_max*100:.1f}%, wpc={wpc_max*100:.0f}%, hi_obs={n_hi}); skipping.")
            checked_quiet.add(vd)
            quiet_changed = True
            continue

        if fig_ml is None:
            fig_ml, ax_ml = make_base_map_fig("ml", non_us_geoms)
            fig_wpc, ax_wpc = make_base_map_fig("wpc", non_us_geoms)
            fig_obs, ax_obs = make_base_map_fig("obs", non_us_geoms)
            fig_ov, ax_ov = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
            fig_ov.patch.set_alpha(0.0); ax_ov.patch.set_alpha(0.0)
            ax_ov.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
            for sp in ax_ov.spines.values():
                sp.set_visible(False)
            fig_ov.subplots_adjust(**SUBPLOT_MARGINS)

        cdir = CASES_DIR / vd
        cdir.mkdir(parents=True, exist_ok=True)
        v_end = datetime.strptime(vd, "%Y%m%d")
        v_beg = v_end - timedelta(days=1)

        # 1. UFVS Base Panel
        clear_arts(dyn_obs)
        ot = np.zeros(conus_mask.shape, dtype=np.float32)
        ot[conus_mask] = bits_to_tier(bt)
        if n_any > 0:
            dyn_obs.append(ax_obs.pcolormesh(lon_2d, lat_2d, np.where(ot >= 0.5, ot, np.nan),
                                             cmap=OBS_CMAP, norm=OBS_NORM, shading="nearest", transform=ccrs.PlateCarree(), zorder=2))
        ax_obs.set_title(
            f"Observed UFVS (40-km) | Valid {v_beg:%m/%d} 12Z – {v_end:%m/%d} 12Z\n"
            f"Flash Flood LSR: {n_lsrf:,}  |  High-Impact: {n_hi:,}  |  Any UFVS: {n_any:,}",
            fontsize=8.8, fontweight="bold", loc="left", linespacing=1.25,
        )
        save_webp(fig_obs, cdir / "ufvs_panel.webp", transparent=False)

        # 2. Transparent UFVS Overlay
        clear_arts(dyn_ov)
        t_land = bits_to_tier(bt)
        for m_val, s_sz, mk, fc, ec, lw, al, zo in [
            (1.0,  7, "o", "#93c5fd", "#1e3a8a", 0.25, 0.45, 2),
            (2.0, 14, "o", "#2563eb", "#ffffff", 0.45, 0.72, 3),
            (3.0, 22, "D", "#1e3a8a", "#ffffff", 0.65, 0.88, 4),
        ]:
            mm = (t_land == m_val)
            if mm.any():
                dyn_ov.append(ax_ov.scatter(land_lons[mm], land_lats[mm], s=s_sz, marker=mk, facecolor=fc,
                                            edgecolor=ec, linewidth=lw, alpha=al, transform=ccrs.PlateCarree(), zorder=zo))
        m4 = (t_land == 4.0)
        if m4.any():
            dyn_ov.append(ax_ov.scatter(land_lons[m4], land_lats[m4], s=34, facecolor="#ffffff", edgecolor="#0f172a",
                                        linewidth=0.75, alpha=0.95, transform=ccrs.PlateCarree(), zorder=5))
            dyn_ov.append(ax_ov.scatter(land_lons[m4], land_lats[m4], s=15, facecolor="#dc2626", edgecolor="none",
                                        alpha=0.98, transform=ccrs.PlateCarree(), zorder=6))
        save_webp(fig_ov, cdir / "ufvs_overlay.webp", transparent=True)

        # 3. Days 5 -> 1 (v4, v3, WPC 09Z)
        lead_stats = {}
        peak_any_all = 0.0
        reg_hits = set()
        fb = lambda v: f"{v:+.3f}" if v is not None else "n/a"
        fc = lambda v: f"{v:.2f}" if v is not None else "n/a"

        for ld in range(5, 0, -1):
            p3, p4, init_ymd = preds_by_vl[(vd, ld)]
            pw = wpc_by_ld[ld]

            b3 = bss_day(ys, discretize_lower(p3, False))
            b4 = bss_day(ys, discretize_lower(p4, False))
            bw = bss_day(ys, discretize_lower(pw, True))
            c3 = csi_day(yhi, p3, 0.15, False)
            c4 = csi_day(yhi, p4, 0.15, False)
            cw = csi_day(yhi, pw, 0.15, True)

            peak_any_all = max(peak_any_all, float(p4.max()), float(p3.max()), float(pw.max()))
            for rc, rm in reg_masks.items():
                if p4[rm].max() >= 0.15 or pw[rm].max() >= 0.145 or int(yhi[rm].sum()) >= 5:
                    reg_hits.add(rc)

            lead_stats[str(ld)] = {
                "init": f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 00Z",
                "peak_v4": round(float(p4.max() * 100.0), 1),
                "peak_v3": round(float(p3.max() * 100.0), 1),
                "peak_wpc": round(float(pw.max() * 100.0), 0),
                "bss_v4": round(b4, 4) if b4 is not None else None,
                "bss_v3": round(b3, 4) if b3 is not None else None,
                "bss_wpc": round(bw, 4) if bw is not None else None,
                "csi_v4": round(c4, 3) if c4 is not None else None,
                "csi_v3": round(c3, 3) if c3 is not None else None,
                "csi_wpc": round(cw, 3) if cw is not None else None,
            }

            for tag, arr, lbl, b_val, c_val in [
                ("v4", p4, "LightGBM v4 (+FFG + AIFS)", b4, c4),
                ("v3", p3, "LightGBM v3 (+FFG)",        b3, c3),
            ]:
                clear_arts(dyn_ml)
                if arr.max() >= 0.05:
                    g2d = unpack_bleed(arr * 100.0)
                    dyn_ml.append(ax_ml.contourf(lon_2d, lat_2d, g2d, levels=ERO_LEVELS, cmap=ERO_CMAP, norm=ERO_NORM,
                                                 extend="neither", transform=ccrs.PlateCarree(), zorder=2))
                    dyn_ml.append(ax_ml.contour(lon_2d, lat_2d, g2d, levels=ERO_LEVELS[:-1], colors="#222222",
                                                linewidths=0.45, alpha=0.60, transform=ccrs.PlateCarree(), zorder=3))
                ax_ml.set_title(
                    f"{lbl}  |  Day {ld} (Init {init_ymd[4:6]}/{init_ymd[6:8]} 00Z)\n"
                    f"Peak: {arr.max()*100:.1f}%  |  Disc BSS: {fb(b_val)}  |  SLGT CSI: {fc(c_val)}",
                    fontsize=8.8, fontweight="bold", loc="left", linespacing=1.25,
                )
                save_webp(fig_ml, cdir / f"{tag}_d{ld}.webp", transparent=False)

            clear_arts(dyn_wpc)
            if pw.max() >= 0.045:
                g2d = np.zeros(conus_mask.shape, dtype=np.float32)
                g2d[conus_mask] = pw * 100.0
                dyn_wpc.append(ax_wpc.pcolormesh(lon_2d, lat_2d, np.where(g2d >= 4.5, g2d + 0.5, np.nan),
                                                 cmap=WPC_CMAP, norm=WPC_NORM, shading="nearest", transform=ccrs.PlateCarree(), zorder=2))
            w_cat = "HIGH" if pw.max() >= 0.69 else ("MDT" if pw.max() >= 0.39 else ("SLGT" if pw.max() >= 0.145 else ("MRGL" if pw.max() >= 0.045 else "NONE")))
            ax_wpc.set_title(
                f"Official WPC 09Z ERO  |  Day {ld} (Issue {init_ymd[4:6]}/{init_ymd[6:8]} 09Z)\n"
                f"Max Cat: {w_cat}  |  Disc BSS: {fb(bw)}  |  SLGT CSI: {fc(cw)}",
                fontsize=8.8, fontweight="bold", loc="left", linespacing=1.25,
            )
            save_webp(fig_wpc, cdir / f"wpc_d{ld}.webp", transparent=False)

        d_wpc = [lead_stats[str(d)]["bss_v4"] - lead_stats[str(d)]["bss_wpc"] for d in range(1, 6)
                 if lead_stats[str(d)]["bss_v4"] is not None and lead_stats[str(d)]["bss_wpc"] is not None]
        d_v3  = [lead_stats[str(d)]["bss_v4"] - lead_stats[str(d)]["bss_v3"] for d in range(1, 6)
                 if lead_stats[str(d)]["bss_v4"] is not None and lead_stats[str(d)]["bss_v3"] is not None]
        max_tier = "HIGH" if peak_any_all >= 0.70 else ("MDT" if peak_any_all >= 0.40 else ("SLGT" if peak_any_all >= 0.15 else "MRGL"))
        pinned = (max_tier in ("MDT", "HIGH")) or (n_hi >= 100)

        existing_cases.append({
            "valid_ymd": vd,
            "valid_label": f"{v_beg:%Y-%m-%d} 12Z – {v_end:%Y-%m-%d} 12Z",
            "short_label": f"Ending 12Z {v_end:%a %Y-%m-%d}",
            "season": month_to_season(v_end.month),
            "max_tier": max_tier,
            "pinned": pinned,
            "peak_v4_max": max(lead_stats[str(d)]["peak_v4"] for d in range(1, 6)),
            "hi_obs": n_hi,
            "lsrf_obs": n_lsrf,
            "mean_diff_wpc": round(float(np.mean(d_wpc)), 4) if d_wpc else None,
            "mean_diff_v3":  round(float(np.mean(d_v3)),  4) if d_v3  else None,
            "regions": sorted(reg_hits),
            "leads": lead_stats,
        })
        added_count += 1
        print(f"  [ADDED] {vd} ({max_tier} | HI obs: {n_hi} | regions: {sorted(reg_hits)})")

    for f in (fig_ml, fig_wpc, fig_obs, fig_ov):
        if f is not None:
            plt.close(f)

    if added_count == 0 and not quiet_changed:
        return

    dedup = {c["valid_ymd"]: c for c in existing_cases}
    all_cases = sorted(dedup.values(), key=lambda c: c["valid_ymd"], reverse=True)

    cur_mb = dir_size_mb(ARCHIVE_DIR)
    if cur_mb > MAX_ARCHIVE_MB:
        prunable = sorted([c for c in all_cases if not c.get("pinned", False)], key=lambda c: c["valid_ymd"])
        pruned_ids = set()
        for c in prunable:
            if cur_mb <= MAX_ARCHIVE_MB * 0.92:
                break
            shutil.rmtree(CASES_DIR / c["valid_ymd"], ignore_errors=True)
            pruned_ids.add(c["valid_ymd"])
            cur_mb = dir_size_mb(ARCHIVE_DIR)
        all_cases = [c for c in all_cases if c["valid_ymd"] not in pruned_ids]
        print(f"[Auto-Archiver] Auto-pruned {len(pruned_ids)} routine SLGT case(s) to stay under {MAX_ARCHIVE_MB:.0f} MB.")

    quiet_sorted = sorted(checked_quiet)[-90:]

    manifest.update({
        "generated_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "max_archive_mb": MAX_ARCHIVE_MB,
        "archive_mb": round(dir_size_mb(ARCHIVE_DIR), 1),
        "count": len(all_cases),
        "checked_quiet_dates": quiet_sorted,
        "cases": all_cases,
    })
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2))
    MANIFEST_JS.write_text("window.V4_ARCHIVE_MANIFEST = " + json.dumps(manifest) + ";\n")
    print(f"[Auto-Archiver] Updated manifest: +{added_count} case(s) | Total: {len(all_cases)} | Size: {manifest['archive_mb']} MB")


if __name__ == "__main__":
    run_archive_updater()
