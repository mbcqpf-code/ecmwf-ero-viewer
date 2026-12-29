import os
import gc
import json
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as path_effects
from matplotlib.colors import ListedColormap, BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import cfgrib
import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import scipy.ndimage as ndimage
from scipy.ndimage import maximum_filter, uniform_filter, gaussian_filter, distance_transform_edt
from scipy.special import expit, logit
from shapely.geometry import shape as shapely_shape
from shapely.ops import unary_union
import xarray as xr

try:
    from shapely import contains_xy as _shapely_contains_xy
except ImportError:
    from shapely.vectorized import contains as _shapely_contains_xy

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    from ffg_live import fetch_live_ffg_0p25, build_v3_feature_matrix
except ImportError:
    fetch_live_ffg_0p25 = None
    build_v3_feature_matrix = None

try:
    from aifs_live import fetch_live_aifs_periods, build_v4_feature_matrix
except ImportError:
    fetch_live_aifs_periods = None
    build_v4_feature_matrix = None

warnings.filterwarnings('ignore')

# ==========================================
# 1. CONFIGURATION & DOMAIN GEOMETRY
# ==========================================
OUTPUT_DIR = Path("docs")
RUNS_DIR = OUTPUT_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
WORKDIR = Path("./temp_download")
WORKDIR.mkdir(exist_ok=True)
CLIMO_PATH = Path("data/era5_conus_pw_percentiles_1950_2025.nc")
IMFC_CLIMO_PATH = Path("data/era5_conus_imfc850_percentiles_1981_2025.nc")
ML_V3_MODEL_DIR = Path("data/models_v3_ffg")
ML_V4_MODEL_DIR = Path("data/models_v4_aifs")
ML_V3_IMPACT_DIR = Path("data/models_v3_impact")
ML_V4_IMPACT_DIR = Path("data/models_v4_impact")
TERRAIN_CANDIDATES = [
    Path("data/static_ecmwf_terrain_0p25.npz"),
    ML_V3_MODEL_DIR / "static_ecmwf_terrain_0p25.npz",
    ML_V3_IMPACT_DIR / "static_ecmwf_terrain_0p25.npz",
    Path("data/models_v2/static_ecmwf_terrain_0p25.npz"),
]

# Official NOAA/NWS ArcGIS REST GeoJSON endpoint for County Warning Area boundaries
CWA_GEOJSON_URL = (
    "https://mapservices.weather.noaa.gov/static/rest/services/"
    "nws_reference_maps/nws_reference_map/MapServer/1/query"
    "?where=1%3D1&outFields=cwa,lon,lat&outSR=4326"
    "&geometryPrecision=3&maxAllowableOffset=0.02&f=geojson"
)
CWA_OVERLAY_PATH = OUTPUT_DIR / "cwa_overlay.png"

# Toggleable Snow Mask Overlay Controls (50-member IFS 24-hr sf / tp)
SNOW_MASK_FRAC_THRESH  = 0.50   # Dim where >= 50% of 24-hr mean QPF falls as snow (SWE)
SNOW_MASK_MIN_TP_IN    = 0.10   # Minimum 24-hr mean QPF floor (inches) to avoid trace noise
SNOW_MASK_LIQ_OVERRIDE = 2.00   # Do NOT mask if mean liquid rain (tp - sf) >= 2.0" (Western rain-on-snow protection)

MAX_RUNS_TO_KEEP = 10
MAX_NEW_ENS_RUNS_PER_JOB = 2
STEP_WORKERS = 2       # Concurrent forecast steps (gentle burst concurrency avoids 503s)
RANGE_WORKERS = 4      # Concurrent byte-range reads per GRIB file

# Direct cloud mirrors (Google Cloud Storage primary, AWS S3 backup — bypasses data.ecmwf.int 503 limits)
CLOUD_MIRRORS = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]

LAT_NORTH, LAT_SOUTH = 50.0, 24.0
LON_WEST, LON_EAST = -125.0, -66.0

# 50 km circular neighborhood footprint at 0.25 deg (~25 km) grid spacing -> radius = 2 cells
RADIUS_PTS = 2
y_g, x_g = np.ogrid[-RADIUS_PTS:RADIUS_PTS + 1, -RADIUS_PTS:RADIUS_PTS + 1]
CIRCULAR_FOOTPRINT_3D = ((x_g**2 + y_g**2) <= RADIUS_PTS**2).astype(np.uint8)[np.newaxis, :, :]

# 150 km circular neighborhood footprint at 0.25 deg -> radius = 6 cells (matches LightGBM v3/v4 training)
y150, x150 = np.ogrid[-6:7, -6:7]
FOOTPRINT_150KM_2D = ((x150**2 + y150**2) <= 36).astype(np.uint8)

# Shared fixed canvas geometry so every product & transparent overlay (CWA + Snow Mask) align pixel-for-pixel
PROJ = ccrs.LambertConformal(central_longitude=-97.5, central_latitude=38.5)
MAP_EXTENT = [-120.0, -72.0, 22.0, 50.0]
FIG_SIZE = (11.2, 8.6)
FIG_DPI = 110
SUBPLOT_MARGINS = dict(left=0.025, right=0.975, top=0.920, bottom=0.125)
CBAR_RECT = [0.16, 0.066, 0.68, 0.025]

_CONUS_GEO_CACHE = {}


def make_http_session():
    session = requests.Session()
    retry = Retry(
        total=8,
        connect=5,
        read=5,
        status=8,
        backoff_factor=2.0,
        status_forcelist=[408, 429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retry)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "ECMWF-IFS-ERO-Viewer/4.3"})
    return session


HTTP = make_http_session()


def _precip_da_to_inches(da):
    """Converts ECMWF tp or sf DataArray to inches safely across both meters (50r1) and kg m**-2 (50r2)."""
    units = str(da.attrs.get("GRIB_units") or da.attrs.get("units") or "").lower()
    vals = da.values.astype(np.float32)
    if ("kg" in units) or ("mm" in units) or ("m**-2" in units) or ("m-2" in units):
        return vals / 25.4
    return vals * 39.3701


def resolve_imfc_climo_path():
    """Finds the 850 hPa IMFC ERA5 climatology NetCDF in data/."""
    if IMFC_CLIMO_PATH.exists():
        return IMFC_CLIMO_PATH
    matches = sorted(Path("data").glob("era5_conus_imfc850_percentiles_*.nc"))
    return matches[-1] if matches else None


def get_conus_geometries(lats, lons):
    """Builds and caches the exact CONUS US land mask (matching training) + non-US mask geometries."""
    key = (len(lats), len(lons), float(lats[0]), float(lons[0]))
    if key in _CONUS_GEO_CACHE:
        return _CONUS_GEO_CACHE[key]

    shp_path = shpreader.natural_earth(resolution="50m", category="cultural", name="admin_0_countries")
    us_geoms, non_us_geoms = [], []
    for rec in shpreader.Reader(shp_path).records():
        if rec.attributes.get("ISO_A3") == "USA" or rec.attributes.get("ADMIN") == "United States of America":
            us_geoms.append(rec.geometry)
        else:
            non_us_geoms.append(rec.geometry)

    lon_2d, lat_2d = np.meshgrid(lons, lats)
    conus_mask = _shapely_contains_xy(unary_union(us_geoms), lon_2d, lat_2d) & (lat_2d >= 25.0) & (lat_2d <= 49.75)
    _CONUS_GEO_CACHE[key] = (conus_mask, non_us_geoms, lon_2d.astype(np.float32), lat_2d.astype(np.float32))
    return _CONUS_GEO_CACHE[key]


def load_ml_ero_bundle(model_dir, label="v3_ffg"):
    """Loads a 5-fold LightGBM ERO ensemble (v3_ffg, v4_aifs, v3_impact, or v4_impact)."""
    if lgb is None:
        print(f"Warning: lightgbm is not installed; skipping ML ERO {label} product.")
        return None

    model_dir = Path(model_dir)
    meta_path = model_dir / "model_meta.json"
    if not meta_path.exists():
        print(f"Info: {meta_path} not found; skipping ML ERO {label} product.")
        return None

    with open(meta_path, "r") as f:
        meta = json.load(f)

    is_aifs_nudger = bool(meta.get("nudger_type") == "init_score_logit")
    uses_ffg = bool(meta.get("uses_ffg", "ffg3h" in meta.get("feature_names", [])))

    if uses_ffg and (fetch_live_ffg_0p25 is None or build_v3_feature_matrix is None):
        print(f"Warning: ffg_live.py not found alongside generate_ifs_ero_viewer.py; skipping ML ERO {label}.")
        return None

    if is_aifs_nudger and (fetch_live_aifs_periods is None or build_v4_feature_matrix is None):
        print(f"Warning: aifs_live.py not found alongside generate_ifs_ero_viewer.py; skipping ML ERO {label}.")
        return None

    terrain = {}
    terrain_path = None
    if not is_aifs_nudger:
        terrain_path = next((p for p in TERRAIN_CANDIDATES if p.exists()), None)
        if terrain_path is None:
            print(f"Warning: static_ecmwf_terrain_0p25.npz not found in {[str(p) for p in TERRAIN_CANDIDATES]}; skipping ML ERO {label}.")
            return None
        t_npz = np.load(terrain_path, allow_pickle=False)
        terrain = {
            k: t_npz[k].astype(np.float32)
            for k in t_npz.files
            if k not in ("lats", "lons", "conus_mask") and t_npz[k].ndim == 2
        }

    boosters = []
    for m_name in meta.get("fold_models", []):
        m_path = model_dir / m_name
        if not m_path.exists():
            print(f"Warning: missing fold model {m_path}; skipping ML ERO {label}.")
            return None
        boosters.append(lgb.Booster(model_file=str(m_path)))

    if not boosters:
        print(f"Warning: no LightGBM fold models listed in {meta_path}; skipping ML ERO {label}.")
        return None

    ffg_sigma = meta.get("ffg_smooth_sigma")
    ffg_sigma = float(ffg_sigma) if ffg_sigma is not None else 0.75

    extra_str = f"n_aifs_members={meta.get('n_aifs_members', 20)}" if is_aifs_nudger else f"uses_ffg={uses_ffg} | terrain={terrain_path}"
    print(
        f"Loaded LightGBM {label} ML ERO ensemble: {len(boosters)} folds | "
        f"{len(meta['feature_names'])} features | {extra_str}"
    )
    return {
        "boosters": boosters,
        "feature_names": list(meta["feature_names"]),
        "smooth_sigma_by_lead": meta.get("smooth_sigma_by_lead", {}),
        "terrain": terrain,
        "version": meta.get("version", label),
        "uses_ffg": uses_ffg,
        "ffg_smooth_sigma": ffg_sigma,
        "is_aifs_nudger": is_aifs_nudger,
        "n_aifs_members": int(meta.get("n_aifs_members", 20)),
    }


def smooth_masked_grid(vals_1d, mask_2d, sigma):
    """Normalized 2D Gaussian convolution over CONUS land (prevents coastal ocean-zero dilution)."""
    if sigma <= 0.0:
        return np.clip(vals_1d, 0.0, 1.0).astype(np.float32)
    g2d = np.zeros(mask_2d.shape, dtype=np.float32)
    g2d[mask_2d] = vals_1d
    w = mask_2d.astype(np.float32)
    num = gaussian_filter(g2d * w, sigma=sigma, mode="constant", cval=0.0)
    den = gaussian_filter(w, sigma=sigma, mode="constant", cval=0.0)
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    return np.clip(out[mask_2d], 0.0, 1.0).astype(np.float32)


def unpack_with_coastal_bleed(vals_1d, mask_2d, max_dist_cells=2.2):
    """Extends CONUS land probabilities ~2 cells across shorelines so Cartopy masks clip cleanly."""
    grid = np.zeros(mask_2d.shape, dtype=np.float32)
    grid[mask_2d] = vals_1d
    dist, (iy, ix) = distance_transform_edt(~mask_2d, return_indices=True)
    return np.where(dist <= max_dist_cells, grid[iy, ix], 0.0).astype(np.float32)


def ensure_cwa_overlay():
    """
    Renders a single transparent NWS CWA border + WFO ID overlay PNG locked to the
    exact same fixed canvas & projection as all forecast graphics. Cached on disk.
    """
    expected_size = (int(round(FIG_SIZE[0] * FIG_DPI)), int(round(FIG_SIZE[1] * FIG_DPI)))
    if CWA_OVERLAY_PATH.exists() and CWA_OVERLAY_PATH.stat().st_size > 5000:
        try:
            with Image.open(CWA_OVERLAY_PATH) as im:
                if im.size == expected_size:
                    return True
        except Exception:
            pass

    print("Generating transparent NWS CWA border overlay from NOAA MapServer...")
    try:
        r = HTTP.get(CWA_GEOJSON_URL, timeout=40)
        r.raise_for_status()
        gj = r.json()
        features = gj.get("features", [])
        if not features:
            raise RuntimeError("Empty GeoJSON returned for NWS CWAs")

        geoms = []
        labels = []
        for feat in features:
            geom_json = feat.get("geometry")
            if not geom_json:
                continue
            geom = shapely_shape(geom_json)
            if geom.is_empty:
                continue
            minx, miny, maxx, maxy = geom.bounds
            if maxx < -127.0 or minx > -64.0 or maxy < 22.0 or miny > 51.0:
                continue
            geoms.append(geom)

            props = feat.get("properties") or {}
            cwa_id = str(props.get("cwa") or props.get("CWA") or "").strip()
            lon_c = props.get("lon") if props.get("lon") is not None else props.get("LON")
            lat_c = props.get("lat") if props.get("lat") is not None else props.get("LAT")
            if lon_c is None or lat_c is None:
                rp = geom.representative_point()
                lon_c, lat_c = rp.x, rp.y
            else:
                lon_c, lat_c = float(lon_c), float(lat_c)
            if cwa_id and 24.3 <= lat_c <= 49.5 and -125.0 <= lon_c <= -66.5:
                labels.append((cwa_id, lon_c, lat_c))

        fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
        for sp in ax.spines.values():
            sp.set_visible(False)

        ax.add_geometries(
            geoms, crs=ccrs.PlateCarree(),
            facecolor="none", edgecolor="#ffffff", linewidth=1.6, alpha=0.60, zorder=2,
        )
        ax.add_geometries(
            geoms, crs=ccrs.PlateCarree(),
            facecolor="none", edgecolor="#0f172a", linewidth=0.80, alpha=0.88, zorder=3,
        )

        halo = [path_effects.withStroke(linewidth=1.8, foreground="white", alpha=0.88)]
        for cwa_id, lon_c, lat_c in labels:
            ax.text(
                lon_c, lat_c, cwa_id, transform=ccrs.PlateCarree(),
                fontsize=6.2, fontweight="bold", color="#0f172a", alpha=0.88,
                ha="center", va="center", clip_on=True, path_effects=halo, zorder=4,
            )

        fig.subplots_adjust(**SUBPLOT_MARGINS)
        fig.savefig(CWA_OVERLAY_PATH, transparent=True)
        plt.close(fig)

        with Image.open(CWA_OVERLAY_PATH) as im:
            im.save(CWA_OVERLAY_PATH, optimize=True)
        print(f"Saved transparent NWS CWA overlay: {CWA_OVERLAY_PATH} ({len(geoms)} CWAs, {expected_size[0]}x{expected_size[1]})")
        return True
    except Exception as e:
        print(f"Warning: could not generate CWA overlay ({e}); overlay button will gracefully hide.")
        return False


def render_snow_mask_overlay(tp_start_in, tp_end_in, sf_start_in, sf_end_in, conus_mask, lon_2d, lat_2d, filename, out_dir):
    """
    Renders a pixel-locked transparent RGBA snowmask overlay for ML ERO maps (v4/v4 Blend/v4 Impact/v3).
    Dims & hatches CONUS land areas where 50-member IFS ensemble-mean snowfall accounts for
    >= 50% of 24-hr QPF (>= 0.10" total) AND mean liquid rain (tp - sf) < 2.0".
    """
    tp_24h = np.clip(tp_end_in - tp_start_in, 0.0, None)
    sf_24h = np.minimum(np.clip(sf_end_in - sf_start_in, 0.0, None), tp_24h)

    mean_tp = tp_24h.mean(axis=0)
    mean_sf = sf_24h.mean(axis=0)
    mean_rain = np.clip(mean_tp - mean_sf, 0.0, None)
    snow_frac = np.where(mean_tp >= SNOW_MASK_MIN_TP_IN, mean_sf / np.maximum(mean_tp, 1e-6), 0.0)

    raw_mask = (
        conus_mask
        & (mean_tp >= SNOW_MASK_MIN_TP_IN)
        & (snow_frac >= SNOW_MASK_FRAC_THRESH)
        & (mean_rain < SNOW_MASK_LIQ_OVERRIDE)
    )

    w = conus_mask.astype(np.float32)
    num = gaussian_filter(raw_mask.astype(np.float32) * w, sigma=0.55, mode="constant", cval=0.0)
    den = gaussian_filter(w, sigma=0.55, mode="constant", cval=0.0)
    mask_smooth = np.where(conus_mask & (den > 1e-6), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)

    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    for sp in ax.spines.values():
        sp.set_visible(False)

    if mask_smooth.max() >= 0.50:
        ax.contourf(
            lon_2d, lat_2d, mask_smooth, levels=[0.50, 1.50],
            colors=["#f8fafc"], alpha=0.58, transform=ccrs.PlateCarree(), zorder=2,
        )
        cs_h = ax.contourf(
            lon_2d, lat_2d, mask_smooth, levels=[0.50, 1.50],
            colors=["none"], hatches=["///"], transform=ccrs.PlateCarree(), zorder=3,
        )
        for artist in getattr(cs_h, "collections", [cs_h]):
            artist.set_edgecolor((0.114, 0.306, 0.847, 0.42))
            artist.set_linewidth(0.0)
        ax.contour(
            lon_2d, lat_2d, mask_smooth, levels=[0.50],
            colors=["#1d4ed8"], linewidths=0.95, linestyles="--", alpha=0.78,
            transform=ccrs.PlateCarree(), zorder=4,
        )
        patch = mpatches.Patch(
            facecolor=(0.973, 0.980, 0.988, 0.90),
            edgecolor=(0.114, 0.306, 0.847, 0.78),
            hatch="///",
            linewidth=0.9,
            label=f'Snow Mask: ≥{int(SNOW_MASK_FRAC_THRESH * 100)}% QPF as Snow (Liquid < {SNOW_MASK_LIQ_OVERRIDE:g}")',
        )
        leg = ax.legend(
            handles=[patch], loc="lower left", bbox_to_anchor=(0.008, 0.014),
            frameon=True, facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="#64748b",
            fontsize=7.8, borderpad=0.45, handlelength=2.0,
        )
        for txt in leg.get_texts():
            txt.set_fontweight("bold")
            txt.set_color("#0f172a")

    fig.subplots_adjust(**SUBPLOT_MARGINS)
    out_path = out_dir / filename
    fig.savefig(out_path, transparent=True)
    plt.close(fig)

    with Image.open(out_path) as im:
        im.save(out_path, optimize=True)


# ==========================================
# 2. DIRECT GCS / S3 INDEX & BYTE-RANGE FETCHER
# ==========================================
def _build_candidate_urls(base_url, date_str, cycle_hr, resol, stream, step):
    """Returns candidate GRIB2 URLs for 0p25/enfo and 0p1/oper."""
    prefix = f"{base_url}/{date_str}/{cycle_hr:02d}z/ifs/{resol}/{stream}/{date_str}{cycle_hr:02d}0000-{step}h-{stream}"
    if stream == "enfo":
        return [f"{prefix}-ef.grib2"]
    return [f"{prefix}-fc-sfc.grib2", f"{prefix}-fc.grib2"]


def _parse_index_byte_ranges(index_text, req_type, levtype, params, levelist=None):
    """Extracts sorted, contiguous-coalesced (start, end) byte ranges from ECMWF JSON .index."""
    raw_ranges = []
    for line in index_text.strip().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") != req_type:
            continue
        if rec.get("levtype") != levtype:
            continue
        if rec.get("param") not in params:
            continue
        if levelist is not None and str(rec.get("levelist")) != str(levelist):
            continue
        off = int(rec["_offset"])
        length = int(rec["_length"])
        raw_ranges.append((off, off + length - 1))

    if not raw_ranges:
        return []

    raw_ranges.sort()
    coalesced = [raw_ranges[0]]
    for start, end in raw_ranges[1:]:
        prev_start, prev_end = coalesced[-1]
        if start == prev_end + 1:
            coalesced[-1] = (prev_start, end)
        else:
            coalesced.append((start, end))
    return coalesced


def fetch_grib_subset_direct(date_str, cycle_hr, resol, stream, req_type, step, levtype, params, target_path, levelist=None):
    """
    Fetches matching GRIB2 messages directly via .index + HTTP Range requests
    from Google Cloud Storage (primary) or AWS S3 (backup).
    """
    target_path = Path(target_path)
    params_set = set(params)
    last_err = None

    for base_url in CLOUD_MIRRORS:
        for grib_url in _build_candidate_urls(base_url, date_str, cycle_hr, resol, stream, step):
            idx_url = grib_url[:-6] + ".index"
            try:
                r_idx = HTTP.get(idx_url, timeout=15)
                if r_idx.status_code != 200:
                    continue

                ranges = _parse_index_byte_ranges(r_idx.text, req_type, levtype, params_set, levelist=levelist)
                if not ranges:
                    continue

                def _get_chunk(byte_pair):
                    s, e = byte_pair
                    resp = HTTP.get(grib_url, headers={"Range": f"bytes={s}-{e}"}, timeout=35)
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code} on range {s}-{e}")
                    return resp.content

                if len(ranges) == 1:
                    chunks = [_get_chunk(ranges[0])]
                else:
                    with ThreadPoolExecutor(max_workers=RANGE_WORKERS) as rpool:
                        chunks = list(rpool.map(_get_chunk, ranges))

                with open(target_path, "wb") as f:
                    for c in chunks:
                        f.write(c)

                if target_path.exists() and target_path.stat().st_size > 1000:
                    return True
            except Exception as e:
                last_err = e
                if target_path.exists():
                    target_path.unlink()
                continue

    raise RuntimeError(f"Failed direct cloud fetch for {date_str} {cycle_hr:02d}Z F{step:03d} ({resol}/{stream}): {last_err}")


def is_ecmwf_step_ready(date_str, cycle_hr, stream, req_type, step_num, resol="0p25"):
    """Checks via HTTP HEAD on the .index file whether the cycle has published through step_num."""
    for base_url in CLOUD_MIRRORS:
        for grib_url in _build_candidate_urls(base_url, date_str, cycle_hr, resol, stream, step_num):
            idx_url = grib_url[:-6] + ".index"
            try:
                r = HTTP.head(idx_url, timeout=10)
                if r.status_code == 200:
                    return True
            except Exception:
                continue
    return False


# ==========================================
# 3. DYNAMIC CYCLE & PERIOD RESOLVER
# ==========================================
def build_synoptic_periods(init_dt):
    """
    Constructs Day 1-5 synoptic periods anchored strictly to 12Z-to-12Z valid windows:
      - 00Z: F012–F132 (Days 1-5)
      - 06Z: F006–F126 (Days 1-5)
      - 12Z: F024–F144 (Days 1-5, adds new Day 5)
      - 18Z: F018–F138 (Days 1-5)
    """
    cycle = init_dt.hour
    first_12z_offset = (12 - cycle) % 24
    if first_12z_offset == 0:
        first_12z_offset = 24

    periods = []
    for day_num in range(1, 6):
        f_s = first_12z_offset + (day_num - 1) * 24
        f_e = f_s + 24
        v_s = init_dt + timedelta(hours=f_s)
        v_e = init_dt + timedelta(hours=f_e)
        end_str = v_e.strftime("%a %m/%d")
        periods.append({
            "id": f"p{day_num}",
            "day_num": day_num,
            "name": f"Ending 12Z {end_str}",
            "f_start": f_s,
            "f_end": f_e,
            "steps": list(range(f_s, f_e + 1, 3)),
            "valid_start": v_s,
            "valid_end": v_e,
            "midpoint_doy": (v_s + timedelta(hours=12)).timetuple().tm_yday,
        })
    return periods


def read_cycle_status(cycle_id):
    flag_file = RUNS_DIR / cycle_id / "complete.json"
    if flag_file.exists() and flag_file.stat().st_size > 0:
        try:
            with open(flag_file, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"cycle": cycle_id, "ens_complete": False, "det_complete": False}


def write_cycle_status(cycle_id, ens_complete, det_complete):
    run_dir = RUNS_DIR / cycle_id
    run_dir.mkdir(parents=True, exist_ok=True)
    flag_file = run_dir / "complete.json"
    with open(flag_file, "w") as f:
        json.dump({
            "cycle": cycle_id,
            "ens_complete": ens_complete,
            "det_complete": det_complete,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }, f, indent=2)


def get_pending_and_available_cycles(max_lookback_hours=36):
    """
    Scans the last 36 hours for 00/06/12/18Z cycles where the 0.25° ensemble has
    finished through its Day 5 end step (126-144h) and has not yet been processed.
    Returns chronological list (oldest first).
    """
    now = datetime.now(timezone.utc)
    anchor = now.replace(minute=0, second=0, microsecond=0)
    pending = []

    for h_back in range(0, max_lookback_hours + 1, 6):
        cand = anchor - timedelta(hours=h_back)
        cycle_hour = (cand.hour // 6) * 6
        cand = cand.replace(hour=cycle_hour)
        date_str = cand.strftime("%Y%m%d")
        cycle_id = cand.strftime("%Y%m%d_%H")

        status = read_cycle_status(cycle_id)
        if status.get("ens_complete"):
            continue

        periods = build_synoptic_periods(cand)
        req_end_step = periods[-1]["f_end"]

        if is_ecmwf_step_ready(date_str, cycle_hour, "enfo", "pf", req_end_step, resol="0p25"):
            pending.append(cand)

    pending.sort()
    return pending


# ==========================================
# 4. COLORMAPS & GRAPHICS RENDERING SYSTEM
# ==========================================
ML_ERO_LEVELS = [5, 15, 25, 40, 55, 70, 100]
ML_ERO_COLORS = [
    "#6eca47",  # 5–15%   (MRGL)
    "#feff45",  # 15–25%  (Low SLGT)
    "#eea92e",  # 25–40%  (High SLGT)
    "#e43316",  # 40–55%  (Low MDT)
    "#94342d",  # 55–70%  (High MDT)
    "#e533f9",  # 70–100% (HIGH)
]
CMAP_ML_ERO = ListedColormap(ML_ERO_COLORS)
NORM_ML_ERO = BoundaryNorm(ML_ERO_LEVELS, CMAP_ML_ERO.N)

PROB_BOUNDS = [5, 10, 15, 20, 30, 40, 50, 70, 90]
PROB_COLORS = ["#7bed9f", "#2ed573", "#ffeaa7", "#fdcb6e", "#f39c12", "#e17055", "#d63031", "#e84393", "#8e44ad"]
CMAP_PROB = ListedColormap(PROB_COLORS)
NORM_PROB = BoundaryNorm(PROB_BOUNDS, CMAP_PROB.N, extend="max")

QPF_BOUNDS = [0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00]
QPF_COLORS = ["#b8e186", "#4dac26", "#6baed6", "#2171b5", "#08306b", "#fee08b", "#fdae61", "#f46d43", "#d53e4f", "#762a83"]
CMAP_QPF = ListedColormap(QPF_COLORS)
NORM_QPF = BoundaryNorm(QPF_BOUNDS, CMAP_QPF.N, extend="max")

CAPE_BOUNDS = [100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000]
CAPE_COLORS = ["#d9f0a3", "#addd8e", "#78c679", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#cc4c02", "#993404", "#67001f"]
CMAP_CAPE = ListedColormap(CAPE_COLORS)
NORM_CAPE = BoundaryNorm(CAPE_BOUNDS, CMAP_CAPE.N, extend="max")

PW_BOUNDS = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50]
PW_COLORS = ["#d0d1e6", "#a6bddb", "#74a9cf", "#3690c0", "#0570b0", "#034e7b", "#41ab5d", "#fe9929", "#ce1256"]
CMAP_PW = ListedColormap(PW_COLORS)
NORM_PW = BoundaryNorm(PW_BOUNDS, CMAP_PW.N, extend="max")

RANK_BOUNDS = [75.0, 85.0, 90.0, 95.0, 97.5, 99.0, 99.5, 100.0]
RANK_COLORS = ["#bdd7e7", "#6baed6", "#3182bd", "#41ab5d", "#feb24c", "#f03b20", "#ae017e"]
CMAP_RANK = ListedColormap(RANK_COLORS)
NORM_RANK = BoundaryNorm(RANK_BOUNDS, CMAP_RANK.N, extend="neither")

IMFC_BOUNDS = [2, 5, 10, 15, 20, 30, 40, 50, 65, 80]
IMFC_COLORS = ["#e0f3db", "#ccebc5", "#a8ddb5", "#7bccc4", "#4eb3d3", "#2b8cbe", "#08589e", "#feb24c", "#f03b20", "#bd0026"]
CMAP_IMFC = ListedColormap(IMFC_COLORS)
NORM_IMFC = BoundaryNorm(IMFC_BOUNDS, CMAP_IMFC.N, extend="max")

ICFC_BOUNDS = [0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.5, 15.0]
ICFC_COLORS = ["#f7fcb9", "#d9f0a3", "#addd8e", "#78c679", "#41ab5d", "#238443", "#feb24c", "#fd8d3c", "#f03b20", "#bd0026"]
CMAP_ICFC = ListedColormap(ICFC_COLORS)
NORM_ICFC = BoundaryNorm(ICFC_BOUNDS, CMAP_ICFC.N, extend="max")

FFI_BOUNDS = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00]
FFI_COLORS = ["#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#fed976", "#feb24c", "#fd8d3c", "#f03b20", "#bd0026"]
CMAP_FFI = ListedColormap(FFI_COLORS)
NORM_FFI = BoundaryNorm(FFI_BOUNDS, CMAP_FFI.N, extend="max")


def save_quantized_png(fig, out_path):
    """Saves on a fixed pixel canvas (no bbox_inches='tight') so all maps & overlays lock pixel-for-pixel."""
    fig.savefig(out_path)
    plt.close(fig)
    with Image.open(out_path) as im:
        im_p = im.convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=256)
        im_p.save(out_path, optimize=True)


def render_ml_ero_plot(
    prob_land_1d, conus_mask, non_us_geoms, lon_2d, lat_2d,
    title, subtitle, filename, out_dir,
    cbar_label="Calibrated 40-km Excessive Rainfall Probability (%)",
):
    """Renders the 6-tier calibrated LightGBM ERO map locked to the exact viewer projection & canvas."""
    peak_pct = float(prob_land_1d.max() * 100.0) if prob_land_1d.size else 0.0
    prob_2d = unpack_with_coastal_bleed(prob_land_1d * 100.0, conus_mask, max_dist_cells=2.2)

    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f8f9fa", zorder=0)

    if peak_pct >= 5.0:
        ax.contourf(
            lon_2d, lat_2d, prob_2d, levels=ML_ERO_LEVELS, cmap=CMAP_ML_ERO, norm=NORM_ML_ERO,
            extend="neither", transform=ccrs.PlateCarree(), zorder=2,
        )
        ax.contour(
            lon_2d, lat_2d, prob_2d, levels=ML_ERO_LEVELS[:-1], colors="#222222",
            linewidths=0.55, alpha=0.65, transform=ccrs.PlateCarree(), zorder=3,
        )
    else:
        ax.text(
            0.5, 0.5, "NO THREAT DETECTED IN THIS WINDOW", transform=ax.transAxes,
            fontsize=18, color="gray", ha="center", va="center", fontweight="bold", alpha=0.6, zorder=7,
        )

    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f5", zorder=4)
    ax.add_feature(cfeature.LAKES, facecolor="#eef2f5", edgecolor="none", zorder=4)
    ax.add_geometries(non_us_geoms, crs=ccrs.PlateCarree(), facecolor="#f8f9fa", edgecolor="none", zorder=4)
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="#666666", linestyle=":", zorder=5)
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0, edgecolor="#333333", zorder=6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.9, edgecolor="#333333", zorder=6)

    ax.set_title(f"{title} | Peak: {peak_pct:.1f}%\n{subtitle}", fontsize=10.3, fontweight="bold", loc="left", linespacing=1.3)

    cbar_ax = fig.add_axes(CBAR_RECT)
    sm = plt.cm.ScalarMappable(cmap=CMAP_ML_ERO, norm=NORM_ML_ERO)
    sm.set_array([])
    cbar = fig.colorbar(
        sm, cax=cbar_ax, orientation="horizontal",
        ticks=ML_ERO_LEVELS, spacing="uniform", drawedges=True,
    )
    cbar.ax.set_xticklabels([f"{v}%" for v in ML_ERO_LEVELS], fontsize=9.5)
    cbar.outline.set_linewidth(0.9)
    cbar.dividers.set_color("#333333")
    cbar.dividers.set_linewidth(0.7)
    cbar.set_label(cbar_label, fontsize=10.5, fontweight="bold")

    for x_pos, lbl in [
        (0.5 / 6, "MRGL"),
        (2.0 / 6, "SLGT"),
        (4.0 / 6, "MDT"),
        (5.5 / 6, "HIGH"),
    ]:
        cbar.ax.text(
            x_pos, 1.18, lbl, transform=cbar.ax.transAxes,
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222222",
        )

    fig.subplots_adjust(**SUBPLOT_MARGINS)
    save_quantized_png(fig, out_dir / filename)


def render_plot(data, lats, lons, title, subtitle, cbar_label, filename, out_dir, plot_type="prob", placeholder_msg=None):
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
    ax.add_feature(cfeature.LAND, facecolor="#f8f9fa")
    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f5")
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0, edgecolor="#333333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.9, edgecolor="#333333")
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="#666666", linestyle=":")
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

    if plot_type == "qpf":
        cmap, norm, bounds, extend = CMAP_QPF, NORM_QPF, QPF_BOUNDS, "max"
        tick_labels = [f'{b:g}"' for b in bounds]
    elif plot_type == "cape":
        cmap, norm, bounds, extend = CMAP_CAPE, NORM_CAPE, CAPE_BOUNDS, "max"
        tick_labels = [f"{int(b)}" for b in bounds]
    elif plot_type == "pw":
        cmap, norm, bounds, extend = CMAP_PW, NORM_PW, PW_BOUNDS, "max"
        tick_labels = [f'{b:.2f}"' for b in bounds]
    elif plot_type == "rank":
        cmap, norm, bounds, extend = CMAP_RANK, NORM_RANK, RANK_BOUNDS, "neither"
        tick_labels = [f"{b:g}%" for b in bounds]
    elif plot_type == "ffi":
        cmap, norm, bounds, extend = CMAP_FFI, NORM_FFI, FFI_BOUNDS, "max"
        tick_labels = [f"{b:g}" for b in bounds]
    else:
        cmap, norm, bounds, extend = CMAP_PROB, NORM_PROB, PROB_BOUNDS, "max"
        tick_labels = [f"{int(b)}%" for b in bounds]

    if placeholder_msg:
        ax.text(0.5, 0.5, placeholder_msg, transform=ax.transAxes,
                fontsize=15, color="#475569", ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.8", facecolor="#f1f5f9", edgecolor="#cbd5e1"))
    elif data is not None and np.any(~np.isnan(data)):
        ax.contourf(lons, lats, data, transform=ccrs.PlateCarree(),
                    levels=bounds, cmap=cmap, norm=norm, extend=extend)
    else:
        ax.text(0.5, 0.5, "NO THREAT DETECTED IN THIS WINDOW", transform=ax.transAxes,
                fontsize=18, color="gray", ha="center", va="center", fontweight="bold", alpha=0.6)

    ax.set_title(f"{title}\n{subtitle}", fontsize=11.0, fontweight="bold", loc="left", linespacing=1.3)

    cbar_ax = fig.add_axes(CBAR_RECT)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend=extend)
    cbar.set_ticks(bounds)
    cbar.ax.set_xticklabels(tick_labels, fontsize=9.5)
    cbar.set_label(cbar_label, fontsize=10.5, fontweight="bold")

    fig.subplots_adjust(**SUBPLOT_MARGINS)
    save_quantized_png(fig, out_dir / filename)


def render_mfc850_plot(imfc_data, mean_qu, mean_qv, prob_persist, lats, lons, title, subtitle, cbar_label, filename, out_dir):
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
    ax.add_feature(cfeature.LAND, facecolor="#f8f9fa")
    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f5")
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0, edgecolor="#333333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.9, edgecolor="#333333")
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="#666666", linestyle=":")
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

    disp_imfc = np.where(imfc_data >= 2.0, imfc_data, np.nan)
    if np.any(~np.isnan(disp_imfc)):
        ax.contourf(lons, lats, disp_imfc, transform=ccrs.PlateCarree(),
                    levels=IMFC_BOUNDS, cmap=CMAP_IMFC, norm=NORM_IMFC, extend="max")

    skip = 6
    LON_2D, LAT_2D = np.meshgrid(lons, lats)
    mag = np.hypot(mean_qu, mean_qv)
    q_mask = mag[::skip, ::skip] >= 40.0

    quiv = ax.quiver(
        LON_2D[::skip, ::skip][q_mask],
        LAT_2D[::skip, ::skip][q_mask],
        mean_qu[::skip, ::skip][q_mask],
        mean_qv[::skip, ::skip][q_mask],
        color="#111111", scale=2200, width=0.0022, headwidth=3.8, headlength=4.5,
        transform=ccrs.PlateCarree(), zorder=5
    )
    ax.quiverkey(
        quiv, X=0.87, Y=1.018, U=150, label="150 g/kg·m/s", labelpos="E",
        coordinates="axes", fontproperties={"size": 8.5, "weight": "bold"}
    )

    if prob_persist.max() >= 30.0:
        cs = ax.contour(
            lons, lats, prob_persist, levels=[30, 60],
            colors=["#880e4f", "#4a148c"], linewidths=[1.2, 1.8], linestyles=["--", "-"],
            transform=ccrs.PlateCarree(), zorder=6
        )
        ax.clabel(cs, fmt="%d%% ≥9h", inline=True, fontsize=8)

    ax.set_title(f"{title}\n{subtitle}", fontsize=11.0, fontweight="bold", loc="left", linespacing=1.3)

    cbar_ax = fig.add_axes(CBAR_RECT)
    sm = plt.cm.ScalarMappable(cmap=CMAP_IMFC, norm=NORM_IMFC)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_ticks(IMFC_BOUNDS)
    cbar.ax.set_xticklabels([f"{b}" for b in IMFC_BOUNDS], fontsize=9.5)
    cbar.set_label(cbar_label, fontsize=10.5, fontweight="bold")

    fig.subplots_adjust(**SUBPLOT_MARGINS)
    save_quantized_png(fig, out_dir / filename)


def render_cfc850_plot(icfc_data, mean_cu, mean_cv, lats, lons, title, subtitle, cbar_label, filename, out_dir):
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI, subplot_kw={"projection": PROJ})
    ax.add_feature(cfeature.LAND, facecolor="#f8f9fa")
    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f5")
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0, edgecolor="#333333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.9, edgecolor="#333333")
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="#666666", linestyle=":")
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())

    disp_icfc = np.where(icfc_data >= 0.5, icfc_data, np.nan)
    if np.any(~np.isnan(disp_icfc)):
        ax.contourf(lons, lats, disp_icfc, transform=ccrs.PlateCarree(),
                    levels=ICFC_BOUNDS, cmap=CMAP_ICFC, norm=NORM_ICFC, extend="max")

    skip = 6
    LON_2D, LAT_2D = np.meshgrid(lons, lats)
    mag = np.hypot(mean_cu, mean_cv)
    q_mask = mag[::skip, ::skip] >= 4.0

    quiv = ax.quiver(
        LON_2D[::skip, ::skip][q_mask],
        LAT_2D[::skip, ::skip][q_mask],
        mean_cu[::skip, ::skip][q_mask],
        mean_cv[::skip, ::skip][q_mask],
        color="#111111", scale=320, width=0.0022, headwidth=3.8, headlength=4.5,
        transform=ccrs.PlateCarree(), zorder=5
    )
    ax.quiverkey(
        quiv, X=0.87, Y=1.018, U=20, label="20 kJ/kg·m/s", labelpos="E",
        coordinates="axes", fontproperties={"size": 8.5, "weight": "bold"}
    )

    ax.set_title(f"{title}\n{subtitle}", fontsize=11.0, fontweight="bold", loc="left", linespacing=1.3)

    cbar_ax = fig.add_axes(CBAR_RECT)
    sm = plt.cm.ScalarMappable(cmap=CMAP_ICFC, norm=NORM_ICFC)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_ticks(ICFC_BOUNDS)
    cbar.ax.set_xticklabels([f"{b:g}" for b in ICFC_BOUNDS], fontsize=9.5)
    cbar.set_label(cbar_label, fontsize=10.5, fontweight="bold")

    fig.subplots_adjust(**SUBPLOT_MARGINS)
    save_quantized_png(fig, out_dir / filename)


# ==========================================
# 5. CLIMATOLOGY PERCENTILE RANK HELPER
# ==========================================
def compute_percentile_rank(fcst_2d, pct_vals, thresh_3d, min_val=0.0):
    rank = np.full_like(fcst_2d, 50.0, dtype=np.float32)
    for i in range(len(pct_vals) - 1):
        low_v, high_v = thresh_3d[i], thresh_3d[i + 1]
        low_p, high_p = pct_vals[i], pct_vals[i + 1]
        mask = (fcst_2d >= low_v) & (fcst_2d < high_v) & (high_v > low_v)
        frac = (fcst_2d[mask] - low_v[mask]) / np.maximum(high_v[mask] - low_v[mask], 1e-6)
        rank[mask] = low_p + frac * (high_p - low_p)
    rank[(fcst_2d >= thresh_3d[-1]) & (fcst_2d > min_val)] = 100.0
    if min_val > 0.0:
        rank[fcst_2d < min_val] = 50.0
    return rank


# ==========================================
# 6. ENSEMBLE (0.25°) & 9KM DETERMINISTIC ENGINES
# ==========================================
def _fetch_ens_step_files(date_str, cycle_hr, cycle_id, step, include_sf=False):
    sfc_file = WORKDIR / f"ens_sfc_{cycle_id}_f{step:03d}.grib2"
    pl_file = WORKDIR / f"ens_pl_{cycle_id}_f{step:03d}.grib2"
    sfc_params = ["tp", "mucape", "tcwv", "sf"] if include_sf else ["tp", "mucape", "tcwv"]
    fetch_grib_subset_direct(
        date_str, cycle_hr, "0p25", "enfo", "pf", step,
        levtype="sfc", params=sfc_params, target_path=sfc_file
    )
    fetch_grib_subset_direct(
        date_str, cycle_hr, "0p25", "enfo", "pf", step,
        levtype="pl", params=["u", "v", "q"], target_path=pl_file, levelist=850
    )
    return sfc_file, pl_file


def _read_surface_vars_single_pass(sfc_file):
    """Decodes tp (in), mucape (J/kg), tcwv (in), and optional sf (in SWE) in one cfgrib scan."""
    datasets = cfgrib.open_datasets(str(sfc_file), backend_kwargs={"indexpath": ""})
    extracted = {}
    lats_out, lons_out = None, None
    try:
        for ds in datasets:
            w_lon = LON_WEST % 360.0 if ds.longitude.max() > 180 else LON_WEST
            e_lon = LON_EAST % 360.0 if ds.longitude.max() > 180 else LON_EAST
            for var_name in ("tp", "mucape", "tcwv", "sf"):
                if var_name in ds and var_name not in extracted:
                    da = ds[var_name].sel(latitude=slice(LAT_NORTH, LAT_SOUTH), longitude=slice(w_lon, e_lon)).load()
                    if "number" in da.dims:
                        da = da.sortby("number")
                    if da.longitude.max() > 180:
                        da = da.assign_coords(longitude=da.longitude - 360.0)
                    if var_name in ("tp", "sf"):
                        extracted[var_name] = _precip_da_to_inches(da)
                    elif var_name == "tcwv":
                        extracted[var_name] = da.values.astype(np.float32) / 25.4
                    else:
                        extracted[var_name] = da.values.astype(np.float32)
                    if lats_out is None:
                        lats_out = da.latitude.values
                        lons_out = da.longitude.values
    finally:
        for ds in datasets:
            ds.close()
    return extracted["tp"], extracted["mucape"], extracted["tcwv"], extracted.get("sf"), lats_out, lons_out


def process_ensemble_cycle(
    init_dt, climo_ds, imfc_climo_ds=None,
    ml_bundle_v3=None, ml_bundle_v4=None,
    ml_bundle_v3_imp=None, ml_bundle_v4_imp=None,
):
    cycle_id = init_dt.strftime("%Y%m%d_%H")
    date_str = init_dt.strftime("%Y%m%d")
    cycle_hr = init_dt.hour
    current_run_dir = RUNS_DIR / cycle_id
    current_run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==========================================")
    print(f"PROCESSING ECMWF 0.25° ENSEMBLE: {cycle_id}")
    print(f"==========================================")
    t0 = time.time()

    periods = build_synoptic_periods(init_dt)
    all_steps = sorted(list({s for p in periods for s in p["steps"]}))
    # Fetch snowfall (sf) ONLY at the 6 12Z period boundary steps (adds ~3-5s total per cycle)
    boundary_steps = {p["f_start"] for p in periods} | {p["f_end"] for p in periods}
    R_EARTH = 6371000.0

    period_state = {}
    lats, lons, lats_rad, lons_rad, cos_lat = None, None, None, None, None
    tp_prev = None

    with ThreadPoolExecutor(max_workers=STEP_WORKERS) as pool:
        futures = {}
        for s in all_steps[:STEP_WORKERS * 2]:
            futures[s] = pool.submit(_fetch_ens_step_files, date_str, cycle_hr, cycle_id, s, s in boundary_steps)

        for idx, step in enumerate(all_steps):
            t_s = time.time()
            ahead_idx = idx + STEP_WORKERS * 2
            if ahead_idx < len(all_steps):
                ahead_step = all_steps[ahead_idx]
                futures[ahead_step] = pool.submit(
                    _fetch_ens_step_files, date_str, cycle_hr, cycle_id, ahead_step, ahead_step in boundary_steps
                )

            sfc_file, pl_file = futures.pop(step).result()

            tp_curr, cape_curr, pw_curr, sf_curr, step_lats, step_lons = _read_surface_vars_single_pass(sfc_file)

            with xr.open_dataset(pl_file, engine="cfgrib", backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa", "level": 850}, "indexpath": ""}) as ds_pl:
                w_lon = LON_WEST % 360.0 if ds_pl.longitude.max() > 180 else LON_WEST
                e_lon = LON_EAST % 360.0 if ds_pl.longitude.max() > 180 else LON_EAST
                pl_sub = ds_pl[["u", "v", "q"]].sel(latitude=slice(LAT_NORTH, LAT_SOUTH), longitude=slice(w_lon, e_lon)).load()
                if "number" in pl_sub.dims:
                    pl_sub = pl_sub.sortby("number")
                q_gkg = pl_sub["q"].values.astype(np.float32) * 1000.0
                u_ms = pl_sub["u"].values.astype(np.float32)
                v_ms = pl_sub["v"].values.astype(np.float32)

            sfc_file.unlink(missing_ok=True)
            pl_file.unlink(missing_ok=True)

            if lats is None:
                lats = step_lats
                lons = step_lons
                lats_rad = np.deg2rad(lats)
                lons_rad = np.deg2rad(lons)
                cos_lat = np.cos(lats_rad)[np.newaxis, :, np.newaxis]
                n_mem, n_lat, n_lon = tp_curr.shape
                for p in periods:
                    period_state[p["id"]] = {
                        "max_3h_qpf": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "tp_start": None,
                        "tp_end": None,
                        "sf_start": None,
                        "sf_end": None,
                        "max_cape": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "max_pw": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "imfc_24h": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "sum_qu": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "sum_qv": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "persist_hrs": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "icfc_24h": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "sum_cu_cape": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                        "sum_cv_cape": np.zeros((n_mem, n_lat, n_lon), dtype=np.float32),
                    }

            delta_3h = np.clip(tp_curr - tp_prev, 0.0, None) if tp_prev is not None else None
            tp_prev = tp_curr

            # 850 hPa Moisture Flux & Convergence
            qu = ndimage.gaussian_filter(q_gkg * u_ms, sigma=(0, 1.2, 1.2))
            qv = ndimage.gaussian_filter(q_gkg * v_ms, sigma=(0, 1.2, 1.2))
            div_qV = (np.gradient(qu, lons_rad, axis=2) + np.gradient(qv * cos_lat, lats_rad, axis=1)) / (R_EARTH * cos_lat)
            mfc_hr = -div_qV * 3600.0
            qV_mag = np.hypot(qu, qv)

            # 850 hPa CAPE Flux & Convergence (kJ/kg)
            cape_kj = np.maximum(cape_curr, 0.0) / 1000.0
            cu_cape = ndimage.gaussian_filter(cape_kj * u_ms, sigma=(0, 1.2, 1.2))
            cv_cape = ndimage.gaussian_filter(cape_kj * v_ms, sigma=(0, 1.2, 1.2))
            div_capeV = (np.gradient(cu_cape, lons_rad, axis=2) + np.gradient(cv_cape * cos_lat, lats_rad, axis=1)) / (R_EARTH * cos_lat)
            cfc_hr = -div_capeV * 3600.0

            for p in periods:
                st = period_state[p["id"]]
                s0, s1 = p["f_start"], p["f_end"]
                if step == s0:
                    st["tp_start"] = tp_curr.copy()
                    if sf_curr is not None:
                        st["sf_start"] = sf_curr.copy()
                if step == s1:
                    st["tp_end"] = tp_curr.copy()
                    if sf_curr is not None:
                        st["sf_end"] = sf_curr.copy()
                if s0 <= step <= s1:
                    st["max_cape"] = np.maximum(st["max_cape"], cape_curr)
                    st["max_pw"] = np.maximum(st["max_pw"], pw_curr)

                    w = 1.5 if (step == s0 or step == s1) else 3.0
                    st["imfc_24h"] += np.maximum(0.0, mfc_hr) * w
                    st["sum_qu"] += qu * w
                    st["sum_qv"] += qv * w
                    st["persist_hrs"] += np.where((qV_mag >= 150.0) & (mfc_hr >= 0.5), w, 0.0)

                    st["icfc_24h"] += np.maximum(0.0, cfc_hr) * w
                    st["sum_cu_cape"] += cu_cape * w
                    st["sum_cv_cape"] += cv_cape * w

                if delta_3h is not None and (s0 < step <= s1):
                    st["max_3h_qpf"] = np.maximum(st["max_3h_qpf"], delta_3h)

            sf_tag = " [+sf]" if sf_curr is not None else ""
            print(f"  [0.25° ENS] Step F{step:03d} ({idx + 1}/{len(all_steps)}){sf_tag} processed in {time.time() - t_s:.1f}s")

    pct_vals = climo_ds["percentile"].values
    imfc_pct_vals = imfc_climo_ds["percentile"].values if imfc_climo_ds is not None else None
    imfc_years_lbl = str(imfc_climo_ds.attrs.get("years", "1981-2025")).replace("-", "–") if imfc_climo_ds is not None else "1981–2025"
    init_lbl = init_dt.strftime("%Y%m%d %H") + "z"

    # Preload CONUS mask, static terrain slice, live IEM FFG, and live AIFS Single+ENS (once per cycle)
    conus_mask, non_us_geoms, lon_2d, lat_2d = get_conus_geometries(lats, lons)
    n_land = int(conus_mask.sum())
    land_lats = lat_2d[conus_mask]
    land_lons = lon_2d[conus_mask]
    terrain_land_map = None
    ffg_ts, ffg3h_land, ffg6h_land = "MISSING", None, None
    aifs_by_period = None

    ref_v3 = ml_bundle_v3 or ml_bundle_v3_imp
    if ref_v3 is not None:
        t_shape = next(iter(ref_v3["terrain"].values())).shape
        if t_shape != conus_mask.shape:
            print(f"Warning: terrain shape {t_shape} != IFS grid {conus_mask.shape}; skipping ML ERO.")
            ml_bundle_v3 = ml_bundle_v4 = ml_bundle_v3_imp = ml_bundle_v4_imp = None
        else:
            terrain_land_map = {k: arr[conus_mask] for k, arr in ref_v3["terrain"].items()}

    if ml_bundle_v3 is not None or ml_bundle_v3_imp is not None:
        t_ffg = time.time()
        ffg_sig = (ml_bundle_v3 or ml_bundle_v3_imp)["ffg_smooth_sigma"]
        ffg_ts, ffg3h_land, ffg6h_land = fetch_live_ffg_0p25(
            init_dt, lats, lons, conus_mask, smooth_sigma=ffg_sig
        )
        valid_pct = float(np.isfinite(ffg3h_land).mean() * 100.0)
        print(f"  [FFG Live] Resolved IEM 5km FFG: {ffg_ts} (valid CONUS land: {valid_pct:.1f}%) in {time.time() - t_ffg:.1f}s")

    need_aifs = (ml_bundle_v4 is not None and ml_bundle_v3 is not None) or (ml_bundle_v4_imp is not None and ml_bundle_v3_imp is not None)
    if need_aifs:
        t_aifs = time.time()
        n_aifs_m = (ml_bundle_v4 or ml_bundle_v4_imp)["n_aifs_members"]
        aifs_by_period = fetch_live_aifs_periods(
            init_dt, periods, lats, lons, conus_mask, n_members=n_aifs_m
        )
        if aifs_by_period is not None:
            print(f"  [AIFS Live] Fetched AIFS Single + {n_aifs_m}m ENS QPF (Days 1–5) in {time.time() - t_aifs:.1f}s")
        else:
            print(f"  [AIFS Live] AIFS not yet ready for {cycle_id}; skipping v4 / v4 Blend / v4 Impact for this cycle (v3 unaffected).")

    prev_q24_mean_land = []
    prev_q24_150max_land = []
    pending_00z_cache = []  # (day_num, valid_ymd, v3_f16, v4_f16, v4_imp_f16_or_None)

    for p_idx, p in enumerate(periods):
        p_id = p["id"]
        st = period_state[p_id]
        valid_str = f"Valid: {p['valid_start'].strftime('%Y-%m-%d %H')}Z – {p['valid_end'].strftime('%Y-%m-%d %H')}Z"
        sub_title = f"{p['name']} (Day {p['day_num']}: F{p['f_start']:03d}–F{p['f_end']:03d}) | {valid_str} (50-Member 0.25° IFS)"

        # 0. Transparent Snow Mask Overlay (50-member IFS sf/tp >= 50% and liquid rain < 2.0")
        if (
            st["tp_start"] is not None and st["tp_end"] is not None
            and st["sf_start"] is not None and st["sf_end"] is not None
        ):
            render_snow_mask_overlay(
                st["tp_start"], st["tp_end"], st["sf_start"], st["sf_end"],
                conus_mask, lon_2d, lat_2d, f"{p_id}_snow_mask.png", current_run_dir,
            )

        # 1. 24-hr Max 3-hr QPF Neighborhood Probabilities (0.5", 1.0", 1.5", 2.0") & 90th Pct
        neigh_qpf = maximum_filter(st["max_3h_qpf"], footprint=CIRCULAR_FOOTPRINT_3D, mode="nearest")
        q3_probs = {}
        for thresh, tag in [(0.5, "050"), (1.0, "100"), (1.5, "150"), (2.0, "200")]:
            raw_prob = (neigh_qpf >= thresh).mean(axis=0) * 100.0
            q3_probs[tag] = raw_prob
            disp_prob = np.where(raw_prob >= 5.0, raw_prob, np.nan)
            render_plot(
                disp_prob, lats, lons,
                f"ECMWF IFS {init_lbl}: Prob of Max 3-hr QPF ≥ {thresh}\" (50-km Neighborhood)",
                sub_title, f"50-km Neighborhood Probability of 3-hr QPF ≥ {thresh}\" (%)",
                f"{p_id}_qpf_prob_{tag}.png", current_run_dir, plot_type="prob"
            )

        qpf_p90 = np.percentile(neigh_qpf, 90, axis=0)
        disp_qpf_p90 = np.where(qpf_p90 >= 0.10, qpf_p90, np.nan)
        render_plot(
            disp_qpf_p90, lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile Max 3-hr QPF (50-km Neighborhood)",
            sub_title, "90th Percentile 3-hr Rainfall Rate within ~50 km (Inches / 3h)",
            f"{p_id}_qpf_p90.png", current_run_dir, plot_type="qpf"
        )

        # Placeholder for 9km deterministic QPF until the ~2-hr delayed 0.1° run arrives
        render_plot(
            None, lats, lons,
            f"ECMWF 9km (0.1°) {init_lbl}: 24-hr Maximum 3-Hourly QPF",
            f"{p['name']} (Day {p['day_num']}: F{p['f_start']:03d}–F{p['f_end']:03d}) | {valid_str} (0.1° Deterministic IFS)",
            "9 km Deterministic Peak 3-hr Rainfall Rate (Inches / 3h)",
            f"{p_id}_qpf_det_9km.png", current_run_dir, plot_type="qpf",
            placeholder_msg="9 KM DETERMINISTIC IFS PENDING (~2 HR DISSEMINATION DELAY)"
        )

        # 2. CAPE: 24-hr Max MUCAPE (Ensemble Mean & 90th Percentile)
        cape_mean = st["max_cape"].mean(axis=0)
        cape_p90 = np.percentile(st["max_cape"], 90, axis=0)
        render_plot(
            np.where(cape_mean >= 100.0, cape_mean, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Ensemble Mean 24-hr Max MUCAPE",
            sub_title, "Ensemble Mean 24-hr Max MUCAPE (J/kg)",
            f"{p_id}_cape_mean.png", current_run_dir, plot_type="cape"
        )
        render_plot(
            np.where(cape_p90 >= 100.0, cape_p90, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile 24-hr Max MUCAPE",
            sub_title, "90th Percentile 24-hr Max MUCAPE (J/kg)",
            f"{p_id}_cape_p90.png", current_run_dir, plot_type="cape"
        )

        # 3. PW: 24-hr Max Precipitable Water Raw (Mean & 90th Percentile)
        pw_mean = st["max_pw"].mean(axis=0)
        pw_p90 = np.percentile(st["max_pw"], 90, axis=0)
        render_plot(
            np.where(pw_mean >= 0.50, pw_mean, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Ensemble Mean 24-hr Max Precipitable Water",
            sub_title, "Ensemble Mean 24-hr Max PWAT (Inches)",
            f"{p_id}_pw_mean.png", current_run_dir, plot_type="pw"
        )
        render_plot(
            np.where(pw_p90 >= 0.50, pw_p90, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile 24-hr Max Precipitable Water",
            sub_title, "90th Percentile 24-hr Max PWAT (Inches)",
            f"{p_id}_pw_p90.png", current_run_dir, plot_type="pw"
        )

        # 4. PW Anomaly vs ERA5 1950–2025 Climatology
        climo_slice = climo_ds["pw_pct"].sel(dayofyear=p["midpoint_doy"]).sel(
            latitude=lats, longitude=lons, method="nearest"
        ).values
        thresh_p90 = climo_slice[np.where(np.isclose(pct_vals, 90.0))[0][0]]
        thresh_p99 = climo_slice[np.where(np.isclose(pct_vals, 99.0))[0][0]]

        rank_mean = compute_percentile_rank(pw_mean, pct_vals, climo_slice)
        rank_p90 = compute_percentile_rank(pw_p90, pct_vals, climo_slice)
        render_plot(
            np.where(rank_mean >= 75.0, rank_mean, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Ensemble Mean PWAT Historical Percentile (1950–2025 ERA5)",
            sub_title, f"ERA5 1950–2025 Climatological Percentile Rank (DOY {p['midpoint_doy']})",
            f"{p_id}_pw_anom_mean.png", current_run_dir, plot_type="rank"
        )
        render_plot(
            np.where(rank_p90 >= 75.0, rank_p90, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile PWAT Historical Percentile (1950–2025 ERA5)",
            sub_title, f"ERA5 1950–2025 Climatological Percentile Rank (DOY {p['midpoint_doy']})",
            f"{p_id}_pw_anom_p90.png", current_run_dir, plot_type="rank"
        )

        prob_pw90 = (st["max_pw"] >= thresh_p90[np.newaxis, :, :]).mean(axis=0) * 100.0
        prob_pw99 = (st["max_pw"] >= thresh_p99[np.newaxis, :, :]).mean(axis=0) * 100.0
        render_plot(
            np.where(prob_pw90 >= 5.0, prob_pw90, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Probability of Exceeding 90th Climo Percentile PWAT",
            sub_title, "Ensemble Probability of Max PWAT > 90th Historical Percentile (%)",
            f"{p_id}_pw_prob_p90.png", current_run_dir, plot_type="prob"
        )
        render_plot(
            np.where(prob_pw99 >= 5.0, prob_pw99, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Probability of Exceeding 99th Climo Percentile PWAT",
            sub_title, "Ensemble Probability of Max PWAT > 99th Historical Percentile (%)",
            f"{p_id}_pw_prob_p99.png", current_run_dir, plot_type="prob"
        )

        # 5. 850 hPa Moisture Transport Convergence & Mean qV (Mean & 90th Pct)
        imfc_mean = st["imfc_24h"].mean(axis=0)
        imfc_p90 = np.percentile(st["imfc_24h"], 90, axis=0)
        mean_qu = (st["sum_qu"] / 24.0).mean(axis=0)
        mean_qv = (st["sum_qv"] / 24.0).mean(axis=0)
        prob_persist = (st["persist_hrs"] >= 9.0).mean(axis=0) * 100.0

        render_mfc850_plot(
            imfc_mean, mean_qu, mean_qv, prob_persist, lats, lons,
            f"ECMWF IFS {init_lbl}: Ensemble Mean 24-hr Integrated 850 hPa MFC & Mean qV",
            sub_title, "24-hr Integrated 850 hPa Moisture Convergence (g/kg) & Vector-Mean qV",
            f"{p_id}_mfc850_mean.png", current_run_dir
        )
        render_mfc850_plot(
            imfc_p90, mean_qu, mean_qv, prob_persist, lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile 24-hr Integrated 850 hPa MFC & Mean qV",
            sub_title, "90th Percentile 24-hr Integrated 850 hPa MFC (g/kg) & Vector-Mean qV",
            f"{p_id}_mfc850_p90.png", current_run_dir
        )

        # 5b. 850 hPa IMFC Anomaly vs ERA5 Climatology
        imfc_thresh_p90 = np.zeros_like(imfc_mean, dtype=np.float32)
        imfc_rank_mean = np.zeros_like(imfc_mean, dtype=np.float32)
        imfc_rank_p90 = np.zeros_like(imfc_mean, dtype=np.float32)
        prob_imfc90 = np.zeros_like(imfc_mean, dtype=np.float32)
        prob_imfc99 = np.zeros_like(imfc_mean, dtype=np.float32)

        if imfc_climo_ds is not None:
            imfc_climo_slice = imfc_climo_ds["imfc850_pct"].sel(dayofyear=p["midpoint_doy"]).sel(
                latitude=lats, longitude=lons, method="nearest"
            ).values
            imfc_thresh_p90 = imfc_climo_slice[np.where(np.isclose(imfc_pct_vals, 90.0))[0][0]]
            imfc_thresh_p99 = imfc_climo_slice[np.where(np.isclose(imfc_pct_vals, 99.0))[0][0]]

            imfc_rank_mean = compute_percentile_rank(imfc_mean, imfc_pct_vals, imfc_climo_slice, min_val=1.0)
            imfc_rank_p90 = compute_percentile_rank(imfc_p90, imfc_pct_vals, imfc_climo_slice, min_val=1.0)

            render_plot(
                np.where(imfc_rank_mean >= 75.0, imfc_rank_mean, np.nan), lats, lons,
                f"ECMWF IFS {init_lbl}: Ensemble Mean 850 hPa IMFC Historical Percentile ({imfc_years_lbl} ERA5)",
                sub_title, f"ERA5 {imfc_years_lbl} Climatological Percentile Rank (DOY {p['midpoint_doy']})",
                f"{p_id}_mfc850_anom_mean.png", current_run_dir, plot_type="rank"
            )
            render_plot(
                np.where(imfc_rank_p90 >= 75.0, imfc_rank_p90, np.nan), lats, lons,
                f"ECMWF IFS {init_lbl}: 90th Percentile 850 hPa IMFC Historical Percentile ({imfc_years_lbl} ERA5)",
                sub_title, f"ERA5 {imfc_years_lbl} Climatological Percentile Rank (DOY {p['midpoint_doy']})",
                f"{p_id}_mfc850_anom_p90.png", current_run_dir, plot_type="rank"
            )

            prob_imfc90 = (st["imfc_24h"] >= np.maximum(imfc_thresh_p90[np.newaxis, :, :], 1.0)).mean(axis=0) * 100.0
            prob_imfc99 = (st["imfc_24h"] >= np.maximum(imfc_thresh_p99[np.newaxis, :, :], 1.0)).mean(axis=0) * 100.0
            render_plot(
                np.where(prob_imfc90 >= 5.0, prob_imfc90, np.nan), lats, lons,
                f"ECMWF IFS {init_lbl}: Probability of Exceeding 90th Climo Percentile 850 hPa IMFC",
                sub_title, "Ensemble Probability of 24-hr 850 hPa IMFC > 90th Historical Percentile (%)",
                f"{p_id}_mfc850_prob_p90.png", current_run_dir, plot_type="prob"
            )
            render_plot(
                np.where(prob_imfc99 >= 5.0, prob_imfc99, np.nan), lats, lons,
                f"ECMWF IFS {init_lbl}: Probability of Exceeding 99th Climo Percentile 850 hPa IMFC",
                sub_title, "Ensemble Probability of 24-hr 850 hPa IMFC > 99th Historical Percentile (%)",
                f"{p_id}_mfc850_prob_p99.png", current_run_dir, plot_type="prob"
            )

        # 6. 850 hPa CAPE Flux Convergence & Mean CAPE*V (Mean & 90th Pct)
        icfc_mean = st["icfc_24h"].mean(axis=0)
        icfc_p90 = np.percentile(st["icfc_24h"], 90, axis=0)
        mean_cu_cape = (st["sum_cu_cape"] / 24.0).mean(axis=0)
        mean_cv_cape = (st["sum_cv_cape"] / 24.0).mean(axis=0)

        render_cfc850_plot(
            icfc_mean, mean_cu_cape, mean_cv_cape, lats, lons,
            f"ECMWF IFS {init_lbl}: Ensemble Mean 24-hr Integrated 850 hPa CAPE Flux Convergence",
            sub_title, "24-hr Integrated 850 hPa CAPE Flux Convergence (kJ/kg) & Vector-Mean CAPE·V",
            f"{p_id}_cfc850_mean.png", current_run_dir
        )
        render_cfc850_plot(
            icfc_p90, mean_cu_cape, mean_cv_cape, lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile 24-hr Integrated 850 hPa CAPE Flux Convergence",
            sub_title, "90th Percentile 24-hr Integrated 850 hPa CAPE Flux Convergence (kJ/kg) & Vector-Mean CAPE·V",
            f"{p_id}_cfc850_p90.png", current_run_dir
        )

        # Shared normalized terms for composites
        m_climo = np.clip(st["max_pw"] / np.maximum(thresh_p90[np.newaxis, :, :], 0.25), 0.0, 1.6)
        m_abs = np.clip(st["max_pw"] / 1.50, 0.4, 1.5)
        term_m = 0.5 * m_climo + 0.5 * m_abs
        term_t_mfc = np.clip(st["imfc_24h"] / 20.0, 0.0, 2.0) * (1.0 + 0.25 * np.clip(st["persist_hrs"] / 9.0, 0.0, 1.5))

        # 7. Pure Environmental Composite (FFEI: NO QPF)
        term_t_cfc = np.clip(0.15 + 0.85 * np.sqrt(np.maximum(st["icfc_24h"], 0.0) / 3.0), 0.15, 2.20)
        ffei_members = (term_m ** 0.60) * (term_t_mfc ** 0.65) * (term_t_cfc ** 1.15)

        ffei_mean = ffei_members.mean(axis=0)
        ffei_p90 = np.percentile(ffei_members, 90, axis=0)
        ffei_prob1 = (ffei_members >= 1.0).mean(axis=0) * 100.0
        ffei_prob2 = (ffei_members >= 2.0).mean(axis=0) * 100.0

        render_plot(
            np.where(ffei_mean >= 0.25, ffei_mean, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Ensemble Mean Flash Flood Environment Index (FFEI — No QPF)",
            sub_title, "Pure Environmental Composite: PW + PW Climo + 850 MFC + 850 CAPE FC",
            f"{p_id}_ffei_mean.png", current_run_dir, plot_type="ffi"
        )
        render_plot(
            np.where(ffei_p90 >= 0.25, ffei_p90, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile Flash Flood Environment Index (FFEI — No QPF)",
            sub_title, "90th Percentile Pure Environmental Composite (PW + PW Climo + 850 MFC + CAPE FC)",
            f"{p_id}_ffei_p90.png", current_run_dir, plot_type="ffi"
        )
        render_plot(
            np.where(ffei_prob1 >= 5.0, ffei_prob1, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Probability of Flash Flood Environment Index ≥ 1.0",
            sub_title, "Ensemble Probability of Notable Environmental Overlap (FFEI ≥ 1.0) (%)",
            f"{p_id}_ffei_prob1.png", current_run_dir, plot_type="prob"
        )
        render_plot(
            np.where(ffei_prob2 >= 5.0, ffei_prob2, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Probability of Flash Flood Environment Index ≥ 2.0",
            sub_title, "Ensemble Probability of High-End Environmental Overlap (FFEI ≥ 2.0) (%)",
            f"{p_id}_ffei_prob2.png", current_run_dir, plot_type="prob"
        )

        # 8. Full Flash Flood Ingredient Composite (FFI: Environment + 50-km 3h QPF)
        term_i = np.clip(0.35 + 0.65 * np.sqrt(np.maximum(st["max_cape"], 0.0) / 1000.0), 0.35, 1.85)
        term_q = np.clip(neigh_qpf / 1.00, 0.0, 2.5)
        ffi_members = ((term_m * term_i * term_t_mfc) ** 0.60) * (term_q ** 0.40)

        ffi_mean = ffi_members.mean(axis=0)
        ffi_p90 = np.percentile(ffi_members, 90, axis=0)
        ffi_prob1 = (ffi_members >= 1.0).mean(axis=0) * 100.0
        ffi_prob2 = (ffi_members >= 2.0).mean(axis=0) * 100.0

        render_plot(
            np.where(ffi_mean >= 0.25, ffi_mean, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Ensemble Mean Flash Flood Ingredient Index (FFI)",
            sub_title, "Composite Index: PW Climo + MUCAPE + 850 IMFC + 50-km 3h QPF",
            f"{p_id}_ffi_mean.png", current_run_dir, plot_type="ffi"
        )
        render_plot(
            np.where(ffi_p90 >= 0.25, ffi_p90, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: 90th Percentile Flash Flood Ingredient Index (FFI)",
            sub_title, "90th Percentile Composite Index (PW + MUCAPE + 850 IMFC + 3h QPF)",
            f"{p_id}_ffi_p90.png", current_run_dir, plot_type="ffi"
        )
        render_plot(
            np.where(ffi_prob1 >= 5.0, ffi_prob1, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Probability of Flash Flood Ingredient Index ≥ 1.0",
            sub_title, "Ensemble Probability of Notable Multi-Ingredient Overlap (FFI ≥ 1.0) (%)",
            f"{p_id}_ffi_prob1.png", current_run_dir, plot_type="prob"
        )
        render_plot(
            np.where(ffi_prob2 >= 5.0, ffi_prob2, np.nan), lats, lons,
            f"ECMWF IFS {init_lbl}: Probability of Flash Flood Ingredient Index ≥ 2.0",
            sub_title, "Ensemble Probability of High-End Flash Flood Overlap (FFI ≥ 2.0) (%)",
            f"{p_id}_ffi_prob2.png", current_run_dir, plot_type="prob"
        )

        # 9. LightGBM Calibrated Excessive Rainfall Probabilities (v3 +FFG, v4 +AIFS, v4 Impact, & v4 Blend)
        if (ml_bundle_v3 is not None or ml_bundle_v3_imp is not None) and st["tp_start"] is not None and st["tp_end"] is not None:
            q3_mean = neigh_qpf.mean(axis=0)
            q3_std = neigh_qpf.std(axis=0)
            q3_150_max = maximum_filter(q3_mean, footprint=FOOTPRINT_150KM_2D, mode="nearest")
            q3_150_mean = uniform_filter(q3_mean, size=13, mode="nearest")

            q24_raw = np.clip(st["tp_end"] - st["tp_start"], 0.0, None)
            nq24 = maximum_filter(q24_raw, footprint=CIRCULAR_FOOTPRINT_3D, mode="nearest")
            q24_mean = nq24.mean(axis=0)
            q24_p90 = np.percentile(nq24, 90, axis=0)
            q24_std = nq24.std(axis=0)
            q24_150_max = maximum_filter(q24_mean, footprint=FOOTPRINT_150KM_2D, mode="nearest")
            q24_150_mean = uniform_filter(q24_mean, size=13, mode="nearest")
            imfc_150_max = maximum_filter(imfc_mean, footprint=FOOTPRINT_150KM_2D, mode="nearest")

            q3_m_l = q3_mean[conus_mask].astype(np.float32)
            q3_p90_l = qpf_p90[conus_mask].astype(np.float32)
            q3_150_l = q3_150_max[conus_mask].astype(np.float32)
            q24_m_l = q24_mean[conus_mask].astype(np.float32)
            q24_150_l = q24_150_max[conus_mask].astype(np.float32)
            pw_m_l = pw_mean[conus_mask].astype(np.float32)
            imfc_m_l = imfc_mean[conus_mask].astype(np.float32)
            cape_90_l = cape_p90[conus_mask].astype(np.float32)

            if p_idx >= 1:
                prev1_q24 = prev_q24_mean_land[p_idx - 1]
                prev1_150 = prev_q24_150max_land[p_idx - 1]
                prior48_q = (prev1_q24 + prev_q24_mean_land[p_idx - 2]) if p_idx >= 2 else prev1_q24
                qpf48_tot = q24_m_l + prev1_q24
            else:
                nan_land = np.full(n_land, np.nan, dtype=np.float32)
                prev1_q24 = prev1_150 = prior48_q = qpf48_tot = nan_land

            prev_q24_mean_land.append(q24_m_l)
            prev_q24_150max_land.append(q24_150_l)

            doy = p["midpoint_doy"]
            feat_dict = {
                "qpf3h_mean": q3_m_l,
                "qpf3h_p90": q3_p90_l,
                "qpf3h_std": q3_std[conus_mask].astype(np.float32),
                "qpf3h_prob_050": q3_probs["050"][conus_mask].astype(np.float32),
                "qpf3h_prob_100": q3_probs["100"][conus_mask].astype(np.float32),
                "qpf3h_prob_150": q3_probs["150"][conus_mask].astype(np.float32),
                "qpf3h_prob_200": q3_probs["200"][conus_mask].astype(np.float32),
                "qpf3h_150km_max": q3_150_l,
                "qpf3h_150km_mean": q3_150_mean[conus_mask].astype(np.float32),
                "qpf24h_mean": q24_m_l,
                "qpf24h_p90": q24_p90[conus_mask].astype(np.float32),
                "qpf24h_std": q24_std[conus_mask].astype(np.float32),
                "qpf24h_prob_100": ((nq24 >= 1.0).mean(axis=0) * 100.0)[conus_mask].astype(np.float32),
                "qpf24h_prob_200": ((nq24 >= 2.0).mean(axis=0) * 100.0)[conus_mask].astype(np.float32),
                "qpf24h_prob_300": ((nq24 >= 3.0).mean(axis=0) * 100.0)[conus_mask].astype(np.float32),
                "qpf24h_150km_max": q24_150_l,
                "qpf24h_150km_mean": q24_150_mean[conus_mask].astype(np.float32),
                "pw_mean": pw_m_l,
                "pw_p90": pw_p90[conus_mask].astype(np.float32),
                "pw_rank_mean": rank_mean[conus_mask].astype(np.float32),
                "pw_rank_p90": rank_p90[conus_mask].astype(np.float32),
                "pw_prob_p90": prob_pw90[conus_mask].astype(np.float32),
                "pw_prob_p99": prob_pw99[conus_mask].astype(np.float32),
                "imfc_mean": imfc_m_l,
                "imfc_p90": imfc_p90[conus_mask].astype(np.float32),
                "imfc_persist_prob": prob_persist[conus_mask].astype(np.float32),
                "imfc_150km_max": imfc_150_max[conus_mask].astype(np.float32),
                "imfc_rank_mean": imfc_rank_mean[conus_mask].astype(np.float32),
                "imfc_rank_p90": imfc_rank_p90[conus_mask].astype(np.float32),
                "imfc_prob_p90": prob_imfc90[conus_mask].astype(np.float32),
                "imfc_prob_p99": prob_imfc99[conus_mask].astype(np.float32),
                "cape_mean": cape_mean[conus_mask].astype(np.float32),
                "cape_p90": cape_90_l,
                "icfc_mean": icfc_mean[conus_mask].astype(np.float32),
                "icfc_p90": icfc_p90[conus_mask].astype(np.float32),
                "qpf3h_ratio_24h": q3_m_l / (q24_m_l + 0.05),
                "pw_x_imfc": pw_m_l * imfc_m_l,
                "qpf3h_x_logcape": q3_p90_l * np.log1p(np.maximum(cape_90_l, 0.0)),
                "qpf3h_disp_ratio": q3_150_l / (q3_m_l + 0.05),
                "prev1d_qpf24h_mean": prev1_q24,
                "prev1d_qpf24h_150km_max": prev1_150,
                "prior48h_qpf_mean": prior48_q,
                "qpf48h_total_mean": qpf48_tot,
                "pw_climo_p90": thresh_p90[conus_mask].astype(np.float32),
                "imfc_climo_p90": imfc_thresh_p90[conus_mask].astype(np.float32),
                "lead_day": np.full(n_land, float(p["day_num"]), dtype=np.float32),
                "sin_doy": np.full(n_land, float(np.sin(2.0 * np.pi * doy / 365.25)), dtype=np.float32),
                "cos_doy": np.full(n_land, float(np.cos(2.0 * np.pi * doy / 365.25)), dtype=np.float32),
                "lat": land_lats,
                "lon": land_lons,
            }
            feat_dict.update(terrain_land_map)

            base_names = list(feat_dict.keys())
            X_base = np.column_stack([feat_dict[name] for name in base_names]).astype(np.float32)

            X_v3 = None
            ml_prob_v3 = None
            ml_prob_v4 = None
            ml_prob_v4_imp = None

            # 9a. Standard LightGBM v3 (+FFG) & 9b. Standard LightGBM v4 (+FFG +AIFS)
            if ml_bundle_v3 is not None:
                X_v3 = build_v3_feature_matrix(
                    X_base, base_names, ml_bundle_v3["feature_names"], ffg3h_land, ffg6h_land
                )
                raw_prob_v3 = np.mean([b.predict(X_v3) for b in ml_bundle_v3["boosters"]], axis=0).astype(np.float32)
                sigma_v3 = float(ml_bundle_v3["smooth_sigma_by_lead"].get(str(p["day_num"]), 0.0))
                ml_prob_v3 = smooth_masked_grid(raw_prob_v3, conus_mask, sigma_v3)

                sub_title_v3 = f"{sub_title} | IEM FFG: {ffg_ts}"
                render_ml_ero_plot(
                    ml_prob_v3, conus_mask, non_us_geoms, lon_2d, lat_2d,
                    f"ECMWF IFS {init_lbl}: ML Excessive Rainfall Probability (LightGBM v3 +FFG)",
                    sub_title_v3, f"{p_id}_ml_ero_v3.png", current_run_dir,
                )

                if ml_bundle_v4 is not None and aifs_by_period is not None and p_id in aifs_by_period:
                    v3_raw_logit = logit(np.clip(raw_prob_v3.astype(np.float64), 1e-6, 1.0 - 1e-6))
                    X_v4 = build_v4_feature_matrix(
                        aifs_by_period[p_id],
                        feat_dict,
                        ffg6h_land,
                        v3_raw_logit.astype(np.float32),
                        int(p["day_num"]),
                        ml_bundle_v4["feature_names"],
                    )
                    mean_delta = np.mean(
                        [b.predict(X_v4, raw_score=True) for b in ml_bundle_v4["boosters"]],
                        axis=0,
                    ).astype(np.float64)
                    raw_prob_v4 = expit(v3_raw_logit + mean_delta).astype(np.float32)
                    sigma_v4 = float(ml_bundle_v4["smooth_sigma_by_lead"].get(str(p["day_num"]), 0.0))
                    ml_prob_v4 = smooth_masked_grid(raw_prob_v4, conus_mask, sigma_v4)

                    sub_title_v4 = (
                        f"{p['name']} (Day {p['day_num']}: F{p['f_start']:03d}–F{p['f_end']:03d}) | "
                        f"{valid_str} | FFG: {ffg_ts} | +AIFS Single+ENS"
                    )
                    render_ml_ero_plot(
                        ml_prob_v4, conus_mask, non_us_geoms, lon_2d, lat_2d,
                        f"ECMWF IFS {init_lbl}: ML Excessive Rainfall Probability (LightGBM v4 +AIFS)",
                        sub_title_v4, f"{p_id}_ml_ero_v4.png", current_run_dir,
                    )

            # 9c. Impact-Based LightGBM v4 Impact (Stage 1 v3_impact + Stage 2 AIFS nudger — LSR + FFW)
            if (
                ml_bundle_v3_imp is not None
                and ml_bundle_v4_imp is not None
                and aifs_by_period is not None
                and p_id in aifs_by_period
            ):
                if X_v3 is not None and ml_bundle_v3_imp["feature_names"] == ml_bundle_v3["feature_names"]:
                    X_v3_imp = X_v3
                else:
                    X_v3_imp = build_v3_feature_matrix(
                        X_base, base_names, ml_bundle_v3_imp["feature_names"], ffg3h_land, ffg6h_land
                    )
                raw_prob_v3_imp = np.mean([b.predict(X_v3_imp) for b in ml_bundle_v3_imp["boosters"]], axis=0).astype(np.float32)
                v3_imp_raw_logit = logit(np.clip(raw_prob_v3_imp.astype(np.float64), 1e-6, 1.0 - 1e-6))

                X_v4_imp = build_v4_feature_matrix(
                    aifs_by_period[p_id],
                    feat_dict,
                    ffg6h_land,
                    v3_imp_raw_logit.astype(np.float32),
                    int(p["day_num"]),
                    ml_bundle_v4_imp["feature_names"],
                )
                mean_delta_imp = np.mean(
                    [b.predict(X_v4_imp, raw_score=True) for b in ml_bundle_v4_imp["boosters"]],
                    axis=0,
                ).astype(np.float64)
                raw_prob_v4_imp = expit(v3_imp_raw_logit + mean_delta_imp).astype(np.float32)
                sigma_v4_imp = float(ml_bundle_v4_imp["smooth_sigma_by_lead"].get(str(p["day_num"]), 0.0))
                ml_prob_v4_imp = smooth_masked_grid(raw_prob_v4_imp, conus_mask, sigma_v4_imp)

                sub_title_imp = (
                    f"{p['name']} (Day {p['day_num']}: F{p['f_start']:03d}–F{p['f_end']:03d}) | "
                    f"{valid_str} | FFG: {ffg_ts} | +AIFS | Impact Floor (LSR + FFW)"
                )
                render_ml_ero_plot(
                    ml_prob_v4_imp, conus_mask, non_us_geoms, lon_2d, lat_2d,
                    f"ECMWF IFS {init_lbl}: ML Flash Flood Impact Probability (LightGBM v4 Impact)",
                    sub_title_imp, f"{p_id}_ml_ero_v4_impact.png", current_run_dir,
                    cbar_label="Calibrated 40-km Flash Flood Impact Probability — LSR + FFW (%)",
                )

            # 9d. LightGBM v4 Blend (50/50 Linear Average: Standard v4 + v4 Impact)
            if ml_prob_v4 is not None and ml_prob_v4_imp is not None:
                ml_prob_v4_blend = (0.5 * ml_prob_v4 + 0.5 * ml_prob_v4_imp).astype(np.float32)
                sub_title_blend = (
                    f"{p['name']} (Day {p['day_num']}: F{p['f_start']:03d}–F{p['f_end']:03d}) | "
                    f"{valid_str} | FFG: {ffg_ts} | +AIFS | 50/50 Blend (v4 + v4 Impact)"
                )
                render_ml_ero_plot(
                    ml_prob_v4_blend, conus_mask, non_us_geoms, lon_2d, lat_2d,
                    f"ECMWF IFS {init_lbl}: ML Excessive Rainfall Blend (50/50 v4 + v4 Impact)",
                    sub_title_blend, f"{p_id}_ml_ero_v4_blend.png", current_run_dir,
                    cbar_label="50/50 Blended 40-km Excessive Rainfall Probability — UFVS + Impact (%)",
                )

            if cycle_hr == 0 and ml_prob_v3 is not None and ml_prob_v4 is not None:
                pending_00z_cache.append((
                    int(p["day_num"]),
                    p["valid_end"].strftime("%Y%m%d"),
                    ml_prob_v3.astype(np.float16),
                    ml_prob_v4.astype(np.float16),
                    ml_prob_v4_imp.astype(np.float16) if ml_prob_v4_imp is not None else None,
                ))

    if cycle_hr == 0 and len(pending_00z_cache) == 5:
        pending_dir = Path("data/archive_pending")
        pending_dir.mkdir(parents=True, exist_ok=True)
        pending_fp = pending_dir / f"pred_{date_str}.npz"
        tmp_p = pending_fp.with_suffix(".tmp.npz")
        save_kw = dict(
            init_date=np.array(date_str),
            lead_days=np.array([x[0] for x in pending_00z_cache], dtype=np.int8),
            valid_dates=np.array([x[1] for x in pending_00z_cache]),
            v3_sm=np.stack([x[2] for x in pending_00z_cache], axis=0),
            v4_sm=np.stack([x[3] for x in pending_00z_cache], axis=0),
        )
        if all(x[4] is not None for x in pending_00z_cache):
            save_kw["v4_imp_sm"] = np.stack([x[4] for x in pending_00z_cache], axis=0)
        np.savez_compressed(tmp_p, **save_kw)
        os.replace(tmp_p, pending_fp)
        print(f"  [Auto-Archiver] Cached 00Z Days 1–5 ML ERO grids -> {pending_fp}")

    del period_state
    gc.collect()
    write_cycle_status(cycle_id, ens_complete=True, det_complete=False)
    print(f"=== Completed 0.25° Ensemble {cycle_id} in {time.time() - t0:.1f}s ===")


def _fetch_det_step_file(date_str, cycle_hr, cycle_id, step):
    fname = WORKDIR / f"det_tp_{cycle_id}_f{step:03d}.grib2"
    fetch_grib_subset_direct(
        date_str, cycle_hr, "0p1", "oper", "fc", step,
        levtype="sfc", params=["tp"], target_path=fname
    )
    return fname


def process_deterministic_9km_cycle(init_dt):
    cycle_id = init_dt.strftime("%Y%m%d_%H")
    date_str = init_dt.strftime("%Y%m%d")
    cycle_hr = init_dt.hour
    current_run_dir = RUNS_DIR / cycle_id

    print(f"\n==========================================")
    print(f"PROCESSING ECMWF 9KM (0.1°) DET QPF: {cycle_id}")
    print(f"==========================================")
    t0 = time.time()

    periods = build_synoptic_periods(init_dt)
    all_steps = sorted(list({s for p in periods for s in p["steps"]}))
    day_max_qpf = {}
    lats, lons, tp_prev = None, None, None

    with ThreadPoolExecutor(max_workers=STEP_WORKERS) as pool:
        futures = {
            s: pool.submit(_fetch_det_step_file, date_str, cycle_hr, cycle_id, s)
            for s in all_steps
        }
        for idx, step in enumerate(all_steps):
            fname = futures.pop(step).result()
            with xr.open_dataset(fname, engine="cfgrib", backend_kwargs={"filter_by_keys": {"shortName": "tp"}, "indexpath": ""}) as ds:
                w_lon = LON_WEST % 360.0 if ds.longitude.max() > 180 else LON_WEST
                e_lon = LON_EAST % 360.0 if ds.longitude.max() > 180 else LON_EAST
                tp_da = ds["tp"].sel(latitude=slice(LAT_NORTH, LAT_SOUTH), longitude=slice(w_lon, e_lon)).load()
                if tp_da.longitude.max() > 180:
                    tp_da = tp_da.assign_coords(longitude=tp_da.longitude - 360.0)
                tp_curr = _precip_da_to_inches(tp_da)
                step_lats = tp_da.latitude.values
                step_lons = tp_da.longitude.values
            fname.unlink(missing_ok=True)

            if lats is None:
                lats = step_lats
                lons = step_lons
                for p in periods:
                    day_max_qpf[p["id"]] = np.zeros((len(lats), len(lons)), dtype=np.float32)

            if tp_prev is not None:
                delta_3h = np.clip(tp_curr - tp_prev, 0.0, None)
                for p in periods:
                    if p["f_start"] < step <= p["f_end"]:
                        day_max_qpf[p["id"]] = np.maximum(day_max_qpf[p["id"]], delta_3h)
            tp_prev = tp_curr

    init_lbl = init_dt.strftime("%Y%m%d %H") + "z"
    for p in periods:
        p_id = p["id"]
        valid_str = f"Valid: {p['valid_start'].strftime('%Y-%m-%d %H')}Z – {p['valid_end'].strftime('%Y-%m-%d %H')}Z"
        sub_title = f"{p['name']} (Day {p['day_num']}: F{p['f_start']:03d}–F{p['f_end']:03d}) | {valid_str} (9 km Deterministic IFS)"
        disp_qpf = np.where(day_max_qpf[p_id] >= 0.10, day_max_qpf[p_id], np.nan)
        render_plot(
            disp_qpf, lats, lons,
            f"ECMWF 9km (0.1°) {init_lbl}: 24-hr Maximum 3-Hourly QPF",
            sub_title, "9 km Deterministic Peak 3-hr Rainfall Rate (Inches / 3h)",
            f"{p_id}_qpf_det_9km.png", current_run_dir, plot_type="qpf"
        )

    write_cycle_status(cycle_id, ens_complete=True, det_complete=True)
    print(f"=== Completed 9km Deterministic {cycle_id} in {time.time() - t0:.1f}s ===")


# ==========================================
# 7. MANIFEST & FRONTEND HTML BUILDER
# ==========================================
def update_manifest_and_html():
    ensure_cwa_overlay()

    all_runs = sorted([
        d for d in os.listdir(RUNS_DIR)
        if (RUNS_DIR / d).is_dir() and read_cycle_status(d).get("ens_complete")
    ], reverse=True)

    if len(all_runs) > MAX_RUNS_TO_KEEP:
        for old in all_runs[MAX_RUNS_TO_KEEP:]:
            shutil.rmtree(RUNS_DIR / old, ignore_errors=True)
    all_runs = all_runs[:MAX_RUNS_TO_KEEP]

    runs_meta = []
    for r in all_runs:
        try:
            r_dt = datetime.strptime(r, "%Y%m%d_%H").replace(tzinfo=timezone.utc)
            r_periods = build_synoptic_periods(r_dt)
            status = read_cycle_status(r)
            runs_meta.append({
                "id": r,
                "label": r_dt.strftime("%Y-%m-%d %Hz"),
                "init": r_dt.strftime("%Y-%m-%dT%H:00:00Z"),
                "det_complete": bool(status.get("det_complete", False)),
                "has_v3": (RUNS_DIR / r / "p1_ml_ero_v3.png").exists(),
                "has_v4": (RUNS_DIR / r / "p1_ml_ero_v4.png").exists(),
                "has_v4_blend": (RUNS_DIR / r / "p1_ml_ero_v4_blend.png").exists(),
                "has_v4_impact": (RUNS_DIR / r / "p1_ml_ero_v4_impact.png").exists(),
                "has_snow_mask": (RUNS_DIR / r / "p1_snow_mask.png").exists(),
                "periods": [
                    {
                        "id": p["id"],
                        "name": p["name"],
                        "valid_start": p["valid_start"].strftime("%Y-%m-%dT%H:00:00Z"),
                        "valid_end": p["valid_end"].strftime("%Y-%m-%dT%H:00:00Z"),
                    }
                    for p in r_periods
                ],
            })
        except Exception:
            continue

    manifest = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "latest": all_runs[0] if all_runs else "",
        "runs": runs_meta,
    }
    with open(OUTPUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    (OUTPUT_DIR / ".nojekyll").touch()
    has_archive = (OUTPUT_DIR / "archive" / "index.html").exists()
    build_frontend_html(OUTPUT_DIR / "index.html", has_archive=has_archive)


def build_frontend_html(dest_path, has_archive=False):
    archive_btn_html = (
        '      <a class="btn btn-ml-v4" href="archive/" style="text-decoration:none;" title="Browse Day 5→1 historical verification archive">📚 Case Archive</a>\n'
        if has_archive else ""
    )

    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>ECMWF IFS Day 1–5 Excessive Rainfall Viewer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    :root {
      --bg: #090d16;
      --panel: #131b2e;
      --pod-bg: #0d1424;
      --border: #232f48;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #2563eb;
      --accent-hover: #3b82f6;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex; flex-direction: column; align-items: center;
      padding: 0 12px;
    }

    /* Compact Top Header with Layout Controls */
    .header {
      width: 100%; max-width: 1320px;
      padding: 10px 4px 6px 4px;
      display: flex; align-items: center; justify-content: space-between;
      flex-wrap: wrap; gap: 10px;
    }
    .header-titles { text-align: left; }
    .header h2 { margin: 0 0 2px 0; font-size: 1.18rem; letter-spacing: 0.1px; }
    .header p { margin: 0; color: var(--muted); font-size: 0.78rem; }

    /* Main Control Card */
    .toolbar {
      width: 100%; max-width: 1320px;
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 12px; margin-bottom: 10px;
      display: flex; flex-direction: column; gap: 8px;
    }
    .row {
      display: flex; align-items: center; justify-content: space-between;
      flex-wrap: wrap; gap: 8px;
    }
    .btn-group {
      display: flex; gap: 4px; align-items: center; flex-wrap: wrap;
    }
    .group-label {
      font-size: 11.5px; font-weight: 700; color: #e2e8f0;
      margin-right: 3px; white-space: nowrap;
    }

    /* Buttons & Selects */
    .btn {
      background: #1e293b; color: #cbd5e1; border: 1px solid var(--border);
      padding: 4px 9px; border-radius: 4px; font-size: 11.5px; font-weight: 600;
      cursor: pointer; transition: 0.14s; white-space: nowrap; line-height: 1.3;
    }
    .btn:hover:not(:disabled) { background: #334155; color: #fff; border-color: #475569; }
    .btn.active { background: var(--accent); color: #fff; border-color: var(--accent-hover); }
    .btn:disabled {
      opacity: 0.35; cursor: not-allowed; border-color: #1e293b; color: #64748b;
    }
    .btn-det { background: #163326; border-color: #26543f; color: #6ee7b7; }
    .btn-det:hover:not(:disabled) { background: #1f4735; color: #fff; }
    .btn-det.active { background: #059669; border-color: #10b981; color: #fff; }
    .btn-ml-v3 { background: #1e1b4b; border-color: #4f46e5; color: #a5b4fc; }
    .btn-ml-v3:hover:not(:disabled) { background: #3730a3; color: #fff; }
    .btn-ml-v3.active { background: #4f46e5; border-color: #818cf8; color: #fff; }
    .btn-ml-v4 { background: #3b0764; border-color: #9333ea; color: #e9d5ff; }
    .btn-ml-v4:hover:not(:disabled) { background: #6b21a8; color: #fff; }
    .btn-ml-v4.active { background: #7c3aed; border-color: #c4b5fd; color: #fff; box-shadow: 0 0 8px rgba(124, 58, 237, 0.45); }
    .btn-ml-imp { background: #134e4a; border-color: #14b8a6; color: #99f6e4; }
    .btn-ml-imp:hover:not(:disabled) { background: #0f766e; color: #fff; }
    .btn-ml-imp.active { background: #0d9488; border-color: #5eead4; color: #fff; box-shadow: 0 0 8px rgba(20, 184, 166, 0.45); }
    .btn-ml-blend { background: linear-gradient(135deg, #3b0764, #134e4a); border-color: #38bdf8; color: #e0f2fe; }
    .btn-ml-blend:hover:not(:disabled) { background: linear-gradient(135deg, #6b21a8, #0f766e); color: #fff; }
    .btn-ml-blend.active { background: linear-gradient(135deg, #7c3aed, #0d9488); border-color: #7dd3fc; color: #fff; box-shadow: 0 0 8px rgba(56, 189, 248, 0.45); }
    .btn-snow { background: #172554; color: #bfdbfe; border-color: #1e40af; }
    .btn-snow:hover:not(:disabled) { background: #1d4ed8; color: #fff; }
    .btn-snow.active { background: #0369a1; border-color: #7dd3fc; color: #fff; }
    .btn-cwa { background: #1e293b; color: #cbd5e1; border-color: #334155; }
    .btn-cwa.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
    .btn-help { background: #1e293b; color: #7dd3fc; border-color: #334155; }
    .btn-help:hover { background: #334155; color: #fff; }

    select {
      background: #0f172a; color: #fff; border: 1px solid var(--border);
      padding: 4px 8px; border-radius: 4px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    }

    /* Categorized Product Pods */
    .product-grid {
      border-top: 1px solid var(--border);
      padding-top: 8px;
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: stretch;
    }
    .pod-row-break {
      flex-basis: 100%;
      height: 0;
    }
    .prod-pod {
      background: var(--pod-bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 7px;
      display: flex;
      align-items: center;
      gap: 4px;
      flex-wrap: wrap;
      transition: border-color 0.15s;
    }
    .prod-pod.active-pod {
      border-color: #3b82f6;
      background: #10192e;
    }
    .prod-pod.ml-pod.active-pod {
      border-color: #c084fc;
      background: #1b102c;
    }
    .pod-title {
      font-size: 9.5px;
      font-weight: 800;
      letter-spacing: 0.4px;
      text-transform: uppercase;
      color: #60a5fa;
      padding-right: 5px;
      border-right: 1px solid var(--border);
      margin-right: 1px;
      white-space: nowrap;
    }
    .prod-pod.ml-pod .pod-title {
      color: #e879f9;
    }
    .prod-pod.env-pod .pod-title {
      color: #34d399;
    }
    .prod-pod.ffi-pod .pod-title {
      color: #fbbf24;
    }
    .prod-pod .btn {
      padding: 3px 6.5px;
      font-size: 11px;
    }

    /* Viewer Stage */
    .viewer-container {
      width: 100%; max-width: 1320px; display: flex; gap: 12px; justify-content: center;
    }
    .viewer-card {
      flex: 1; background: #000; border-radius: 8px; overflow: hidden;
      box-shadow: 0 10px 25px rgba(0,0,0,0.6); position: relative; border: 1px solid var(--border);
      display: flex; flex-direction: column;
    }
    .pane-toolbar {
      display: none; background: #0f172a; border-bottom: 1px solid var(--border);
      padding: 6px 10px; font-size: 11.5px; align-items: center; justify-content: space-between;
      flex-wrap: wrap; gap: 6px;
    }
    .img-stage {
      position: relative;
      width: 100%;
      line-height: 0;
    }
    .img-stage img.base-map {
      width: 100%;
      height: auto;
      display: block;
    }
    .img-stage img.snow-overlay {
      display: none;
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      user-select: none;
      z-index: 4;
    }
    .img-stage img.cwa-overlay {
      display: none;
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      user-select: none;
      z-index: 5;
    }
    .img-fallback {
      display: none;
      padding: 80px 20px;
      text-align: center;
      color: var(--muted);
      background: #0b1120;
      font-size: 0.9rem;
      font-weight: 600;
      line-height: 1.4;
    }

    /* Modal Help Styling */
    .modal-overlay {
      display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
      background: rgba(0, 0, 0, 0.75); z-index: 9999; justify-content: center; align-items: center;
    }
    .modal-overlay.open { display: flex; }
    .modal-content {
      background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
      width: 90%; max-width: 850px; max-height: 85vh; overflow-y: auto; padding: 20px 24px;
      box-shadow: 0 20px 40px rgba(0,0,0,0.8); color: var(--text);
    }
    .modal-header {
      display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border);
      padding-bottom: 10px; margin-bottom: 14px;
    }
    .modal-header h3 { margin: 0; font-size: 1.2rem; color: #60a5fa; }
    .modal-close {
      background: transparent; border: none; font-size: 24px; color: var(--muted); cursor: pointer;
    }
    .modal-close:hover { color: #fff; }
    .help-grid { display: flex; flex-direction: column; gap: 12px; }
    .help-section {
      background: #0b1120; border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px;
    }
    .help-section h4 { margin: 0 0 6px 0; font-size: 0.95rem; color: #38bdf8; }
    .help-item { margin-bottom: 6px; font-size: 0.85rem; line-height: 1.45; }
    .help-item:last-child { margin-bottom: 0; }
    .help-item b { color: #e2e8f0; }

    .footer { margin: 10px 0 18px 0; color: var(--muted); font-size: 11.5px; text-align: center; }
    kbd { background: #1e293b; border: 1px solid #334155; padding: 2px 5px; border-radius: 3px; }
  </style>
</head>
<body>
  <div class="header">
    <div class="header-titles">
      <h2>ECMWF IFS Day 1–5 Excessive Rainfall &amp; Moisture Guidance</h2>
      <p id="subStatus">50-Member 0.25° IFS + LightGBM ML ERO (v4 +AIFS / v4 Blend / v4 Impact / v3 +FFG) + 9 km (0.1°) Deterministic IFS</p>
    </div>
    <div class="btn-group">
      <span class="group-label">View:</span>
      <button class="btn active" id="btnSingle" onclick="setLayout('single')">Single</button>
      <button class="btn" id="btnSplit" onclick="setLayout('split')">Split</button>
      <button class="btn btn-snow active" id="btnSnow" onclick="toggleSnowOverlay()" title="Dim ML ERO areas where ≥50% of 24-hr QPF falls as snow and liquid rain < 2.0&quot; (Shortcut: M)">❄️ Snow Mask</button>
      <button class="btn btn-cwa" id="btnCwa" onclick="toggleCwaOverlay()" title="Overlay NWS County Warning Area borders &amp; WFO IDs (Shortcut: C)">🗺️ CWA Borders</button>
__ARCHIVE_BTN__      <button class="btn btn-help" onclick="toggleHelpModal(true)" title="View explanation of products (Shortcut: ? or H)">ℹ️ Guide</button>
    </div>
  </div>

  <div class="toolbar" id="mainToolbar">
    <!-- ROW 1: Temporal Controls -->
    <div class="row">
      <div class="btn-group">
        <span class="group-label">Model Run:</span>
        <button class="btn" id="btnNewer" onclick="stepRun(-1)" title="Step to newer run (Arrow Up)">▲ Newer</button>
        <select id="runSelect" onchange="onMainRunChange()"></select>
        <button class="btn" id="btnOlder" onclick="stepRun(1)" title="Step to older run (Arrow Down)">▼ Older</button>
      </div>

      <div class="btn-group" id="periodBox">
        <span class="group-label">Valid Period (12Z–12Z):</span>
        <div id="periodButtons" class="btn-group"></div>
      </div>
    </div>

    <!-- ROW 2+: Categorized Parameter Pods -->
    <div class="product-grid" id="productGrid"></div>
  </div>

  <div class="viewer-container" id="viewerContainer">
    <div class="viewer-card" id="cardPrimary">
      <div class="pane-toolbar" id="pane1Bar">
        <span style="font-weight:bold; color:#60a5fa;">Pane 1 (Left):</span>
        <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
          <select id="pane1Run" onchange="onPane1RunChange()"></select>
          <select id="pane1Period" onchange="updatePane1()"></select>
          <select id="pane1Prod" onchange="updatePane1()"></select>
        </div>
      </div>
      <div class="img-stage">
        <img id="imgPrimary" class="base-map" src="" alt="Primary IFS Graphic"
             onload="onMapLoad('Primary')" onerror="onMapError('Primary')">
        <img id="snowPrimary" class="snow-overlay" src="" alt=""
             onload="onSnowLoad('Primary')" onerror="onSnowError('Primary')">
        <img id="cwaPrimary" class="cwa-overlay" src="cwa_overlay.png" alt="" onerror="cwaOverlayMissing=true; syncCwaOverlays();">
      </div>
      <div id="errPrimary" class="img-fallback">Graphic not available for this archived cycle (e.g., pre-v4 Blend/Impact run — select a newer cycle).</div>
    </div>

    <div class="viewer-card" id="cardSecondary" style="display:none;">
      <div class="pane-toolbar" id="pane2Bar">
        <span style="font-weight:bold; color:#f59e0b;">Pane 2 (Right):</span>
        <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
          <select id="pane2Run" onchange="onPane2RunChange()"></select>
          <select id="pane2Period" onchange="updatePane2()"></select>
          <select id="pane2Prod" onchange="updatePane2()"></select>
        </div>
      </div>
      <div class="img-stage">
        <img id="imgSecondary" class="base-map" src="" alt="Secondary IFS Graphic"
             onload="onMapLoad('Secondary')" onerror="onMapError('Secondary')">
        <img id="snowSecondary" class="snow-overlay" src="" alt=""
             onload="onSnowLoad('Secondary')" onerror="onSnowError('Secondary')">
        <img id="cwaSecondary" class="cwa-overlay" src="cwa_overlay.png" alt="" onerror="cwaOverlayMissing=true; syncCwaOverlays();">
      </div>
      <div id="errSecondary" class="img-fallback">Graphic not available for this archived cycle (e.g., pre-v4 Blend/Impact run — select a newer cycle).</div>
    </div>
  </div>

  <div id="helpModal" class="modal-overlay" onclick="onModalOverlayClick(event)">
    <div class="modal-content" onclick="event.stopPropagation()">
      <div class="modal-header">
        <h3>ECMWF IFS Day 1–5 ERO Viewer — Product Guide</h3>
        <button class="modal-close" onclick="toggleHelpModal(false)">&times;</button>
      </div>
      <div class="help-grid">
        <div class="help-section">
          <h4>🤖 ML ERO — LightGBM v4 (+AIFS), v4 Blend, v4 Impact (LSR+FFW), &amp; v3 (+FFG)</h4>
          <div class="help-item">
            <b>LightGBM v4 (+AIFS, Default):</b> Full UFVS-calibrated Excessive Rainfall Guidance using a 2nd-stage residual nudger (<code>logit(v4) = logit(v3_raw) + Δ_AIFS</code>) driven by real-time <b>ECMWF AIFS Single + AIFS-ENS 6-hr/24-hr QPF</b>, AIFS-to-IFS axis-disagreement ratios, FFG ratios, and QPF-free environmental context (<code>FFEI</code> &amp; <code>MUCAPE</code>). Trained against impact-weighted WPC UFVS observations (Flash LSR = 1.00, Dual ST4&gt;FFG &amp; ARI = 0.80, Single FFG/ARI = 0.45, Flood LSR/USGS = 0.25).
          </div>
          <div class="help-item">
            <b>LightGBM v4 Blend (50/50 Linear Average):</b> Equal average of Standard <code>v4 (+AIFS)</code> and <code>v4 Impact</code>. Keeps full weight on warned/LSR flash flood cores while halving unwarned FFG/ARI-only exceedances—useful for cooling chronic West Coast / regional hot spots without sacrificing broad POD.
          </div>
          <div class="help-item">
            <b>LightGBM v4 Impact (ERO Floor — LSR + FFW Only):</b> Same IFS + FFG + AIFS two-stage architecture, retrained exclusively on real-world flash flood impacts: <b>Flash Flood LSRs (1.00)</b>, <b>Considerable / Emergency FFWs (1.00)</b>, and <b>Base FFWs (0.60)</b>, excluding pure FFG/ARI exceedances. Runs cooler with lower POD but very low FAR—best used in <b>Split View (<code>S</code>)</b> beside Standard <code>v4 (+AIFS)</code> as a high-confidence <b>ERO floor</b> to separate true impact corridors from FFG/ARI-driven hot spots.
          </div>
          <div class="help-item">
            <b>LightGBM v3 (+FFG):</b> IFS-only 2-year baseline (371 cycles, 1,855 grids) with lightly smoothed (σ=0.75) live <b>NWS RFC 5 km Flash Flood Guidance (3-hr &amp; 6-hr FFG)</b> from IEM and explicit QPF-to-FFG ratios.
          </div>
          <div class="help-item">
            <b>❄️ Snow Mask Overlay (Shortcut: <code>M</code>, Default ON for ML ERO):</b> Semi-transparent frosted hatch dimming CONUS areas where 50-member IFS ensemble-mean 24-hr snowfall water equivalent (<code>sf</code>) is <b>≥50% of total QPF</b> (≥0.10" total) <b>and</b> mean liquid rainfall (<code>tp − sf</code>) is <b>&lt; 2.0"</b>. The 2.0" liquid override preserves major Western / mountain rain-on-snow corridors; toggle off anytime to inspect raw unmasked probabilities along uncertain rain/snow lines.
          </div>
          <div class="help-item">
            <b>6-Tier Probability Scale:</b> Aligned directly to operational WPC ERO risk categories with split SLGT/MDT sub-tiers: <b>5–15% (MRGL)</b>, <b>15–25% &amp; 25–40% (SLGT)</b>, <b>40–55% &amp; 55–70% (MDT)</b>, and <b>≥70% (HIGH)</b>.
          </div>
        </div>

        <div class="help-section">
          <h4>🌧️ 3-Hr QPF (24-hr Max 3-Hourly Rate — 0.25° ENS &amp; 9 km DET)</h4>
          <div class="help-item">
            <b>0.5", 1.0", 1.5", 2.0":</b> 50-km (~2 grid-cell) neighborhood probability that a member's peak 3-hourly rainfall rate exceeds the threshold during the 12Z–12Z synoptic window.
          </div>
          <div class="help-item">
            <b>90th Pct:</b> 90th percentile of the 50-km neighborhood maximum 3-hourly QPF across all 50 members (reasonable worst-case intensity ceiling).
          </div>
          <div class="help-item">
            <b>9km Det:</b> High-resolution 0.1° (~9 km) deterministic IFS 24-hour maximum 3-hourly rainfall rate. Disseminated ~2 hours after the 0.25° ensemble and backfilled automatically.
          </div>
        </div>

        <div class="help-section">
          <h4>⚡ MUCAPE (24-hr Max Instability)</h4>
          <div class="help-item">
            <b>Mean &amp; 90th Pct:</b> Ensemble mean and 90th percentile of each member's 24-hour maximum Most Unstable CAPE (J/kg), highlighting both surface-based warm sectors and elevated nocturnal instability.
          </div>
        </div>

        <div class="help-section">
          <h4>🔥 850 hPa CAPE Flux Convergence &amp; Transport</h4>
          <div class="help-item">
            <b>Mean &amp; 90th Pct:</b> Time-integrated positive 850 hPa CAPE Flux Convergence (<code>-∇·(MUCAPE × V850)</code>, in kJ/kg) over 24 hours, overlaid with 24-hour vector-mean instability transport arrows (<code>MUCAPE × V850</code>).
          </div>
        </div>

        <div class="help-section">
          <h4>🌬️ 850 hPa Moisture Flux Convergence (Raw &amp; ERA5 1981–2025 Climatology)</h4>
          <div class="help-item">
            <b>850 MFC — Mean &amp; 90th Pct:</b> Time-integrated positive 850 hPa Moisture Flux Convergence (g/kg) over 24 hours, overlaid with 24-hour vector-mean moisture transport (qV) arrows and magenta persistence contours (≥30% / ≥60% of members sustaining |qV| ≥ 150 g/kg·m/s and MFC ≥ 0.5 g/kg/hr for ≥9 hours).
          </div>
          <div class="help-item">
            <b>850 MFC Climo:</b> Exact historical percentile rank (75th–100th) and exceedance probabilities (&gt;90th / &gt;99th) versus 45 years (1981–2025) of 3-hourly ERA5 12Z–12Z IMFC.
          </div>
        </div>

        <div class="help-section">
          <h4>💧 PWAT (Raw Inches &amp; ERA5 1950–2025 Climatological Percentiles)</h4>
          <div class="help-item">
            <b>PWAT &amp; PWAT Climo:</b> Ensemble mean and 90th percentile 24-hour maximum PWAT (inches), plus exact historical percentile rank and exceedance probabilities versus 76 years (1950–2025) of ERA5.
          </div>
        </div>

        <div class="help-section">
          <h4>🌿 Env Composite (FFEI, No QPF) &amp; 🎯 FF Composite (FFI, With QPF)</h4>
          <div class="help-item">
            <b>Env Composite (FFEI):</b> QPF-independent convective-weighted environmental index combining PWAT, ERA5 PWAT anomaly, 850 hPa IMFC (+ persistence), and 850 hPa CAPE Flux Convergence.
          </div>
          <div class="help-item">
            <b>FF Composite (FFI):</b> Blends normalized environmental ingredients (60%) with 50-km 3-hr QPF (40%). On both indices: <b>1.0–2.0</b> = notable overlap; <b>2.0–3.0</b> = high-end setup; <b>≥3.0</b> = extreme alignment.
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    Shortcuts: <kbd>1</kbd>–<kbd>5</kbd> Valid Period &nbsp;|&nbsp; <kbd>←</kbd> / <kbd>→</kbd> Step Product &nbsp;|&nbsp; <kbd>↑</kbd> / <kbd>↓</kbd> Trend Cycles (dprog/dt with Valid Time Lock) &nbsp;|&nbsp; <kbd>S</kbd> Split View &nbsp;|&nbsp; <kbd>M</kbd> Snow Mask &nbsp;|&nbsp; <kbd>C</kbd> CWA Borders &nbsp;|&nbsp; <kbd>?</kbd> Guide
  </div>

  <script>
    let manifest = { runs: [] };
    let currentRunId = '';
    let currentProd = 'ml_ero_v4';
    let currentPeriod = 'p1';
    let currentValidEnd = '';
    let layoutMode = 'single';
    let showCwa = localStorage.getItem('ifs_ero_show_cwa') === '1';
    let showSnow = localStorage.getItem('ifs_ero_show_snow') !== '0'; // Default ON for ML ERO
    let cwaOverlayMissing = false;
    const mapLoaded = { Primary: false, Secondary: false };
    const snowLoaded = { Primary: false, Secondary: false };
    const paneState = {
      Primary:   { runId: '', periodId: '', prod: '' },
      Secondary: { runId: '', periodId: '', prod: '' }
    };
    const preloadedImages = new Map();
    const ML_PROD_IDS = new Set(['ml_ero_v4', 'ml_ero_v4_blend', 'ml_ero_v4_impact', 'ml_ero_v3']);

    const PRODUCT_GROUPS = [
      // ROW 1: Raw Fields (QPF -> MUCAPE -> CAPE FC -> MFC -> PW)
      {
        group: '3-Hr QPF',
        items: [
          { id: 'qpf_prob_050', name: '0.5"', fullName: 'QPF ≥ 0.5" (3h)' },
          { id: 'qpf_prob_100', name: '1.0"', fullName: 'QPF ≥ 1.0" (3h)' },
          { id: 'qpf_prob_150', name: '1.5"', fullName: 'QPF ≥ 1.5" (3h)' },
          { id: 'qpf_prob_200', name: '2.0"', fullName: 'QPF ≥ 2.0" (3h)' },
          { id: 'qpf_p90',      name: '90th Pct', fullName: '90th Pct 3h QPF' },
          { id: 'qpf_det_9km',  name: '9km Det', fullName: '9km Det 3h QPF', isDet: true }
        ]
      },
      {
        group: 'MUCAPE',
        items: [
          { id: 'cape_mean', name: 'Mean', fullName: 'MUCAPE Mean' },
          { id: 'cape_p90',  name: '90th Pct', fullName: 'MUCAPE 90th Pct' }
        ]
      },
      {
        group: '850 CAPE FC',
        items: [
          { id: 'cfc850_mean', name: 'Mean', fullName: '850 CAPE FC Mean' },
          { id: 'cfc850_p90',  name: '90th Pct', fullName: '850 CAPE FC 90th Pct' }
        ]
      },
      {
        group: '850 MFC',
        items: [
          { id: 'mfc850_mean', name: 'Mean', fullName: '850 MFC Mean' },
          { id: 'mfc850_p90',  name: '90th Pct', fullName: '850 MFC 90th Pct' }
        ]
      },
      {
        group: 'PWAT (in)',
        breakAfter: true,
        items: [
          { id: 'pw_mean', name: 'Mean', fullName: 'PWAT Mean (in)' },
          { id: 'pw_p90',  name: '90th Pct', fullName: 'PWAT 90th Pct (in)' }
        ]
      },

      // ROW 2: Climatological Anomalies
      {
        group: '850 MFC Climo (ERA5)',
        items: [
          { id: 'mfc850_anom_mean', name: 'Mean Rank', fullName: '850 MFC Climo Rank (Mean)' },
          { id: 'mfc850_anom_p90',  name: '90th Rank', fullName: '850 MFC Climo Rank (90th)' },
          { id: 'mfc850_prob_p90',  name: 'Prob >90th', fullName: 'Prob 850 MFC > 90th Pct' },
          { id: 'mfc850_prob_p99',  name: 'Prob >99th', fullName: 'Prob 850 MFC > 99th Pct' }
        ]
      },
      {
        group: 'PWAT Climo (ERA5)',
        breakAfter: true,
        items: [
          { id: 'pw_anom_mean', name: 'Mean Rank', fullName: 'PW Climo Rank (Mean)' },
          { id: 'pw_anom_p90',  name: '90th Rank', fullName: 'PW Climo Rank (90th)' },
          { id: 'pw_prob_p90',  name: 'Prob >90th', fullName: 'Prob PW > 90th Pct' },
          { id: 'pw_prob_p99',  name: 'Prob >99th', fullName: 'Prob PW > 99th Pct' }
        ]
      },

      // ROW 3: ML ERO (v4 default + v4 Blend + v4 Impact floor + v3) & Composites
      {
        group: 'ML ERO',
        isMl: true,
        items: [
          { id: 'ml_ero_v4',        name: 'v4 (+AIFS)', fullName: 'ML ERO Probability (LightGBM v4 +FFG +AIFS)',      isMlV4Btn: true },
          { id: 'ml_ero_v4_blend',  name: 'v4 Blend',   fullName: 'ML ERO Blend (50/50 Standard v4 + v4 Impact)',     isMlBlendBtn: true },
          { id: 'ml_ero_v4_impact', name: 'v4 Impact',  fullName: 'ML Impact Floor (LightGBM v4 Impact — LSR + FFW)', isMlImpBtn: true },
          { id: 'ml_ero_v3',        name: 'v3 (+FFG)',  fullName: 'ML ERO Probability (LightGBM v3 +FFG)',            isMlV3Btn: true }
        ]
      },
      {
        group: 'Env Composite',
        isEnv: true,
        items: [
          { id: 'ffei_mean',  name: 'Mean',       fullName: 'Env Composite Mean (No QPF)' },
          { id: 'ffei_p90',   name: '90th Pct',   fullName: 'Env Composite 90th Pct (No QPF)' },
          { id: 'ffei_prob1', name: 'Prob ≥ 1.0', fullName: 'Prob Env Composite ≥ 1.0' },
          { id: 'ffei_prob2', name: 'Prob ≥ 2.0', fullName: 'Prob Env Composite ≥ 2.0' }
        ]
      },
      {
        group: 'FF Composite',
        isFfi: true,
        items: [
          { id: 'ffi_mean',  name: 'Mean',       fullName: 'FF Composite Mean (With QPF)' },
          { id: 'ffi_p90',   name: '90th Pct',   fullName: 'FF Composite 90th Pct (With QPF)' },
          { id: 'ffi_prob1', name: 'Prob ≥ 1.0', fullName: 'Prob FF Composite ≥ 1.0' },
          { id: 'ffi_prob2', name: 'Prob ≥ 2.0', fullName: 'Prob FF Composite ≥ 2.0' }
        ]
      }
    ];

    const PRODUCTS = PRODUCT_GROUPS.flatMap(g => g.items);

    function onMapLoad(slot) {
      mapLoaded[slot] = true;
      document.getElementById(`img${slot}`).style.display = 'block';
      document.getElementById(`err${slot}`).style.display = 'none';
      syncCwaOverlays();
      syncSnowOverlays();
    }

    function onMapError(slot) {
      mapLoaded[slot] = false;
      document.getElementById(`img${slot}`).style.display = 'none';
      document.getElementById(`err${slot}`).style.display = 'block';
      syncCwaOverlays();
      syncSnowOverlays();
    }

    function onSnowLoad(slot) {
      snowLoaded[slot] = true;
      syncSnowOverlays();
    }

    function onSnowError(slot) {
      snowLoaded[slot] = false;
      syncSnowOverlays();
    }

    function syncCwaOverlays() {
      const btn = document.getElementById('btnCwa');
      if (btn) btn.classList.toggle('active', showCwa && !cwaOverlayMissing);
      ['Primary', 'Secondary'].forEach(slot => {
        const el = document.getElementById(`cwa${slot}`);
        if (el) {
          el.style.display = (showCwa && !cwaOverlayMissing && mapLoaded[slot]) ? 'block' : 'none';
        }
      });
    }

    function updateSnowOverlayForSlot(slot, runId, periodId, prod) {
      paneState[slot] = { runId, periodId, prod };
      const el = document.getElementById(`snow${slot}`);
      if (!el) return;
      const runObj = manifest.runs.find(r => r.id === runId);
      const wantSnow = ML_PROD_IDS.has(prod) && runObj && runObj.has_snow_mask;
      if (!wantSnow) {
        snowLoaded[slot] = false;
        el.style.display = 'none';
        return;
      }
      const url = getImageUrl(runId, periodId, 'snow_mask');
      if (el.getAttribute('data-url') !== url) {
        snowLoaded[slot] = false;
        el.setAttribute('data-url', url);
        el.src = url;
      }
      syncSnowOverlays();
    }

    function syncSnowOverlays() {
      const btn = document.getElementById('btnSnow');
      if (btn) btn.classList.toggle('active', showSnow);
      ['Primary', 'Secondary'].forEach(slot => {
        const el = document.getElementById(`snow${slot}`);
        if (!el) return;
        const st = paneState[slot];
        const runObj = manifest.runs.find(r => r.id === st.runId);
        const applicable = showSnow && ML_PROD_IDS.has(st.prod) && runObj && runObj.has_snow_mask;
        el.style.display = (applicable && mapLoaded[slot] && snowLoaded[slot]) ? 'block' : 'none';
      });
    }

    function toggleCwaOverlay() {
      showCwa = !showCwa;
      localStorage.setItem('ifs_ero_show_cwa', showCwa ? '1' : '0');
      syncCwaOverlays();
    }

    function toggleSnowOverlay() {
      showSnow = !showSnow;
      localStorage.setItem('ifs_ero_show_snow', showSnow ? '1' : '0');
      syncSnowOverlays();
    }

    function renderProductPods() {
      const grid = document.getElementById('productGrid');
      grid.innerHTML = PRODUCT_GROUPS.map((grp, gIdx) => {
        const hasActive = grp.items.some(it => it.id === currentProd);
        const podExtraCls = grp.isMl ? ' ml-pod' : (grp.isEnv ? ' env-pod' : (grp.isFfi ? ' ffi-pod' : ''));
        const btns = grp.items.map(it => {
          const extraCls = it.isDet
            ? ' btn-det'
            : (it.isMlV4Btn ? ' btn-ml-v4' : (it.isMlBlendBtn ? ' btn-ml-blend' : (it.isMlImpBtn ? ' btn-ml-imp' : (it.isMlV3Btn ? ' btn-ml-v3' : ''))));
          const actCls = it.id === currentProd ? ' active' : '';
          return `<button class="btn${extraCls}${actCls}" data-prod="${it.id}" onclick="setProduct(this)">${it.name}</button>`;
        }).join('');
        const rowBreak = grp.breakAfter ? '<div class="pod-row-break"></div>' : '';
        return `<div class="prod-pod${podExtraCls}${hasActive ? ' active-pod' : ''}" data-pod="${gIdx}">
          <span class="pod-title">${grp.group}</span>${btns}
        </div>${rowBreak}`;
      }).join('');
    }

    function buildGroupedSelectOptions() {
      return PRODUCT_GROUPS.map(grp =>
        `<optgroup label="${grp.group}">` +
        grp.items.map(it => `<option value="${it.id}">${it.fullName}</option>`).join('') +
        `</optgroup>`
      ).join('');
    }

    async function init() {
      renderProductPods();
      syncCwaOverlays();
      syncSnowOverlays();
      try {
        const res = await fetch('manifest.json?t=' + Date.now());
        manifest = await res.json();
        if (!manifest.runs || manifest.runs.length === 0) return;

        if (manifest.updated_utc) {
          document.getElementById('subStatus').textContent =
            `50-Member 0.25° IFS + LightGBM ML ERO (v4 +AIFS / v4 Blend / v4 Impact / v3 +FFG) + 9 km (0.1°) Deterministic IFS  |  Last Checked: ${manifest.updated_utc}`;
        }

        currentRunId = manifest.latest || manifest.runs[0].id;
        const activeRun = manifest.runs.find(r => r.id === currentRunId) || manifest.runs[0];

        if (activeRun.has_v4) {
          currentProd = 'ml_ero_v4';
        } else if (activeRun.has_v4_blend) {
          currentProd = 'ml_ero_v4_blend';
        } else if (activeRun.has_v4_impact) {
          currentProd = 'ml_ero_v4_impact';
        } else if (activeRun.has_v3) {
          currentProd = 'ml_ero_v3';
        } else {
          currentProd = 'qpf_prob_100';
        }
        renderProductPods();

        if (activeRun.periods.length > 0) {
          currentPeriod = activeRun.periods[0].id;
          currentValidEnd = activeRun.periods[0].valid_end;
        }

        const runSel = document.getElementById('runSelect');
        const optionsHtml = manifest.runs.map((r, i) => {
          const detTag = r.det_complete ? '' : ' [9km pending]';
          return `<option value="${r.id}">${r.label}${i === 0 ? ' (Latest)' : ''}${detTag}</option>`;
        }).join('');
        runSel.innerHTML = optionsHtml;
        runSel.value = currentRunId;

        const groupedProdHtml = buildGroupedSelectOptions();
        ['pane1', 'pane2'].forEach(p => {
          document.getElementById(`${p}Run`).innerHTML = optionsHtml;
          document.getElementById(`${p}Prod`).innerHTML = groupedProdHtml;
        });

        renderPeriodButtons(activeRun);
        initSplitScreen(activeRun);
        preloadRunImages(currentRunId);
        updateSingleViewer();
        updateNavButtons();
      } catch (e) {
        console.error("Manifest load failed.", e);
      }
    }

    function renderPeriodButtons(runObj) {
      const pBox = document.getElementById('periodButtons');
      pBox.innerHTML = runObj.periods.map((p, idx) =>
        `<button class="btn ${p.id === currentPeriod ? 'active' : ''}" data-period="${p.id}" title="Shortcut: ${idx + 1}" onclick="setPeriod('${p.id}')">${p.name}</button>`
      ).join('');
    }

    function initSplitScreen(activeRun) {
      document.getElementById('pane1Run').value = currentRunId;
      populatePeriodDropdown('pane1', activeRun);
      document.getElementById('pane1Period').value = currentPeriod;
      document.getElementById('pane1Prod').value = currentProd;

      // Smart side-by-side comparison: pair Standard v4 <-> v4 Blend automatically!
      const isMlProd = ML_PROD_IDS.has(currentProd);
      if (isMlProd && (activeRun.has_v4 || activeRun.has_v4_blend || activeRun.has_v4_impact || activeRun.has_v3)) {
        let peerProd = null;
        if (currentProd === 'ml_ero_v4') {
          peerProd = activeRun.has_v4_blend ? 'ml_ero_v4_blend' : (activeRun.has_v4_impact ? 'ml_ero_v4_impact' : (activeRun.has_v3 ? 'ml_ero_v3' : null));
        } else if (currentProd === 'ml_ero_v4_blend' || currentProd === 'ml_ero_v4_impact') {
          peerProd = activeRun.has_v4 ? 'ml_ero_v4' : (activeRun.has_v3 ? 'ml_ero_v3' : null);
        } else if (currentProd === 'ml_ero_v3') {
          peerProd = activeRun.has_v4 ? 'ml_ero_v4' : (activeRun.has_v4_blend ? 'ml_ero_v4_blend' : (activeRun.has_v4_impact ? 'ml_ero_v4_impact' : null));
        }
        if (peerProd) {
          document.getElementById('pane2Run').value = activeRun.id;
          populatePeriodDropdown('pane2', activeRun);
          document.getElementById('pane2Period').value = currentPeriod;
          document.getElementById('pane2Prod').value = peerProd;
          return;
        }
      }

      const secondaryRun = manifest.runs.length > 1 ? manifest.runs[1] : activeRun;
      document.getElementById('pane2Run').value = secondaryRun.id;
      populatePeriodDropdown('pane2', secondaryRun);

      const matchP = secondaryRun.periods.find(p => p.valid_end === currentValidEnd);
      document.getElementById('pane2Period').value = matchP ? matchP.id : secondaryRun.periods[0].id;
      document.getElementById('pane2Prod').value = manifest.runs.length > 1 ? currentProd : 'qpf_prob_100';
    }

    function populatePeriodDropdown(panePrefix, runObj) {
      document.getElementById(`${panePrefix}Period`).innerHTML = runObj.periods.map(pr =>
        `<option value="${pr.id}">${pr.name}</option>`
      ).join('');
    }

    function updateNavButtons() {
      const btnNewer = document.getElementById('btnNewer');
      const btnOlder = document.getElementById('btnOlder');
      const curIdx = manifest.runs.findIndex(r => r.id === currentRunId);
      if (curIdx === -1) return;

      const hasNewer = (curIdx > 0) && manifest.runs[curIdx - 1].periods.some(p => p.valid_end === currentValidEnd);
      const hasOlder = (curIdx < manifest.runs.length - 1) && manifest.runs[curIdx + 1].periods.some(p => p.valid_end === currentValidEnd);

      btnNewer.disabled = !hasNewer;
      btnOlder.disabled = !hasOlder;
      btnNewer.title = !hasNewer ? "No newer run covers this ending valid time" : "Step to newer run (Arrow Up)";
      btnOlder.title = !hasOlder ? "Reached earliest run covering this ending valid time" : "Step to older run (Arrow Down)";
    }

    function changeRun(newRunId, targetPeriodId) {
      const newRunObj = manifest.runs.find(r => r.id === newRunId);
      if (!newRunObj) return;

      currentRunId = newRunId;
      document.getElementById('runSelect').value = newRunId;

      if (targetPeriodId) {
        currentPeriod = targetPeriodId;
        const pObj = newRunObj.periods.find(p => p.id === targetPeriodId);
        if (pObj) currentValidEnd = pObj.valid_end;
      } else {
        const match = newRunObj.periods.find(p => p.valid_end === currentValidEnd);
        if (match) {
          currentPeriod = match.id;
        } else {
          const fallback = newRunObj.periods[newRunObj.periods.length - 1];
          currentPeriod = fallback.id;
          currentValidEnd = fallback.valid_end;
        }
      }

      renderPeriodButtons(newRunObj);
      preloadRunImages(newRunId);
      updateSingleViewer();
      updateNavButtons();
    }

    function getImageUrl(runId, periodId, prod) {
      return `runs/${runId}/${periodId}_${prod}.png`;
    }

    function preloadRunImages(runId) {
      const runObj = manifest.runs.find(r => r.id === runId);
      if (!runObj) return;

      PRODUCTS.forEach(p => {
        if (p.id === 'ml_ero_v3' && !runObj.has_v3) return;
        if (p.id === 'ml_ero_v4' && !runObj.has_v4) return;
        if (p.id === 'ml_ero_v4_blend' && !runObj.has_v4_blend) return;
        if (p.id === 'ml_ero_v4_impact' && !runObj.has_v4_impact) return;
        runObj.periods.forEach(pr => {
          const u = getImageUrl(runId, pr.id, p.id);
          if (!preloadedImages.has(u)) {
            const im = new Image(); im.src = u; preloadedImages.set(u, im);
          }
        });
      });

      if (runObj.has_snow_mask) {
        runObj.periods.forEach(pr => {
          const u = getImageUrl(runId, pr.id, 'snow_mask');
          if (!preloadedImages.has(u)) {
            const im = new Image(); im.src = u; preloadedImages.set(u, im);
          }
        });
      }
    }

    function setProduct(btn) {
      currentProd = btn.getAttribute('data-prod');
      renderProductPods();
      updateSingleViewer();
      updateNavButtons();
    }

    function setPeriod(pId) {
      currentPeriod = pId;
      const activeRun = manifest.runs.find(r => r.id === currentRunId);
      if (activeRun) {
        const pObj = activeRun.periods.find(p => p.id === pId);
        if (pObj) currentValidEnd = pObj.valid_end;
        renderPeriodButtons(activeRun);
      }
      updateSingleViewer();
      updateNavButtons();
    }

    function onMainRunChange() {
      changeRun(document.getElementById('runSelect').value, null);
    }

    function stepRun(delta) {
      const curIdx = manifest.runs.findIndex(r => r.id === currentRunId);
      if (curIdx === -1) return;

      const nextIdx = curIdx + delta;
      if (nextIdx < 0 || nextIdx >= manifest.runs.length) return;

      const candidateRun = manifest.runs[nextIdx];
      const matchP = candidateRun.periods.find(p => p.valid_end === currentValidEnd);
      if (!matchP) return;

      changeRun(candidateRun.id, matchP.id);
    }

    function stepProduct(delta) {
      const prodIds = PRODUCTS.map(p => p.id);
      let idx = prodIds.indexOf(currentProd) + delta;
      if (idx < 0) idx = prodIds.length - 1;
      if (idx >= prodIds.length) idx = 0;
      const nextBtn = document.querySelector(`[data-prod="${prodIds[idx]}"]`);
      if (nextBtn) setProduct(nextBtn);
    }

    function setLayout(mode) {
      layoutMode = mode;
      document.getElementById('btnSingle').classList.toggle('active', mode === 'single');
      document.getElementById('btnSplit').classList.toggle('active', mode === 'split');

      const isSplit = mode === 'split';
      document.getElementById('cardSecondary').style.display = isSplit ? 'flex' : 'none';
      document.getElementById('pane1Bar').style.display = isSplit ? 'flex' : 'none';
      document.getElementById('pane2Bar').style.display = isSplit ? 'flex' : 'none';

      if (isSplit) {
        const activeRun = manifest.runs.find(r => r.id === currentRunId);
        initSplitScreen(activeRun);
        updatePane1();
        updatePane2();
      } else {
        updateSingleViewer();
      }
    }

    function updateSingleViewer() {
      if (layoutMode === 'split') return;
      document.getElementById('imgPrimary').src = getImageUrl(currentRunId, currentPeriod, currentProd);
      updateSnowOverlayForSlot('Primary', currentRunId, currentPeriod, currentProd);
    }

    function updatePane1() {
      const r = document.getElementById('pane1Run').value;
      const p = document.getElementById('pane1Period').value;
      const prod = document.getElementById('pane1Prod').value;
      document.getElementById('imgPrimary').src = getImageUrl(r, p, prod);
      updateSnowOverlayForSlot('Primary', r, p, prod);
    }

    function updatePane2() {
      const r = document.getElementById('pane2Run').value;
      const p = document.getElementById('pane2Period').value;
      const prod = document.getElementById('pane2Prod').value;
      preloadRunImages(r);
      document.getElementById('imgSecondary').src = getImageUrl(r, p, prod);
      updateSnowOverlayForSlot('Secondary', r, p, prod);
    }

    function onPane1RunChange() {
      const rId = document.getElementById('pane1Run').value;
      const runObj = manifest.runs.find(r => r.id === rId);
      populatePeriodDropdown('pane1', runObj);
      updatePane1();
    }

    function onPane2RunChange() {
      const rId = document.getElementById('pane2Run').value;
      const runObj = manifest.runs.find(r => r.id === rId);
      populatePeriodDropdown('pane2', runObj);
      updatePane2();
    }

    function toggleHelpModal(show) {
      document.getElementById('helpModal').classList.toggle('open', show);
    }

    function onModalOverlayClick(e) {
      if (e.target.classList.contains('modal-overlay')) {
        toggleHelpModal(false);
      }
    }

    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.key >= '1' && e.key <= '5') {
        const pIdx = parseInt(e.key, 10) - 1;
        const activeRun = manifest.runs.find(r => r.id === currentRunId);
        if (activeRun && activeRun.periods[pIdx]) {
          e.preventDefault();
          setPeriod(activeRun.periods[pIdx].id);
        }
        return;
      }

      if (e.key === 'ArrowUp') { e.preventDefault(); stepRun(-1); }
      if (e.key === 'ArrowDown') { e.preventDefault(); stepRun(1); }
      if (e.key === 'ArrowLeft') { e.preventDefault(); stepProduct(-1); }
      if (e.key === 'ArrowRight') { e.preventDefault(); stepProduct(1); }
      if (e.key === 's' || e.key === 'S') { setLayout(layoutMode === 'single' ? 'split' : 'single'); }
      if (e.key === 'm' || e.key === 'M') { toggleSnowOverlay(); }
      if (e.key === 'c' || e.key === 'C') { toggleCwaOverlay(); }
      if (e.key === '?' || e.key === 'h' || e.key === 'H') {
        const modal = document.getElementById('helpModal');
        toggleHelpModal(!modal.classList.contains('open'));
      }
      if (e.key === 'Escape') { toggleHelpModal(false); }
    });

    init();
  </script>
</body>
</html>
"""
    html = html.replace("__ARCHIVE_BTN__", archive_btn_html)
    with open(dest_path, "w") as f:
        f.write(html)


# ==========================================
# 8. MAIN PRODUCTION ENGINE & BACKFILLER
# ==========================================
def run_production():
    print("==========================================")
    print("CHECKING FOR ECMWF IFS CYCLES TO PROCESS...")
    print("==========================================")

    existing_dirs = sorted([
        d for d in os.listdir(RUNS_DIR)
        if (RUNS_DIR / d).is_dir() and read_cycle_status(d).get("ens_complete")
    ])
    pending_cycles = get_pending_and_available_cycles(max_lookback_hours=36)

    # First-run bootstrap: grab ONLY the single newest available cycle (no backfill)
    if not existing_dirs and pending_cycles:
        pending_cycles = [pending_cycles[-1]]
        print(f"Initial bootstrap run: selecting latest cycle {pending_cycles[0].strftime('%Y%m%d_%H')}")
    elif existing_dirs and pending_cycles:
        oldest_kept = datetime.strptime(existing_dirs[0], "%Y%m%d_%H").replace(tzinfo=timezone.utc)
        pending_cycles = [c for c in pending_cycles if c > oldest_kept]
        if pending_cycles:
            print(f"Found {len(pending_cycles)} new/backfill ensemble cycle(s): {[c.strftime('%Y%m%d_%H') for c in pending_cycles]}")

    if pending_cycles:
        climo_ds = xr.open_dataset(CLIMO_PATH)
        imfc_path = resolve_imfc_climo_path()
        imfc_climo_ds = xr.open_dataset(imfc_path) if imfc_path else None
        if imfc_climo_ds is not None:
            print(f"Loaded 850 hPa IMFC climatology: {imfc_path}")
        else:
            print("Warning: 850 hPa IMFC climatology NetCDF not found in data/; skipping IMFC climo plots.")
        ml_bundle_v3 = load_ml_ero_bundle(ML_V3_MODEL_DIR, label="v3_ffg")
        ml_bundle_v4 = load_ml_ero_bundle(ML_V4_MODEL_DIR, label="v4_aifs")
        if ml_bundle_v4 is not None and ml_bundle_v3 is None:
            print("Warning: v4_aifs requires v3_ffg as its init_score base model; skipping v4_aifs.")
            ml_bundle_v4 = None

        ml_bundle_v3_imp = load_ml_ero_bundle(ML_V3_IMPACT_DIR, label="v3_impact")
        ml_bundle_v4_imp = load_ml_ero_bundle(ML_V4_IMPACT_DIR, label="v4_impact")
        if ml_bundle_v4_imp is not None and ml_bundle_v3_imp is None:
            print("Warning: v4_impact requires v3_impact as its init_score base model; skipping v4_impact.")
            ml_bundle_v4_imp = None

        try:
            for cand_dt in pending_cycles[:MAX_NEW_ENS_RUNS_PER_JOB]:
                process_ensemble_cycle(
                    cand_dt, climo_ds, imfc_climo_ds=imfc_climo_ds,
                    ml_bundle_v3=ml_bundle_v3, ml_bundle_v4=ml_bundle_v4,
                    ml_bundle_v3_imp=ml_bundle_v3_imp, ml_bundle_v4_imp=ml_bundle_v4_imp,
                )
        except Exception as e:
            print(f"Warning: cycle processing interrupted ({e}); will retry on next scheduled run.")
        finally:
            climo_ds.close()
            if imfc_climo_ds is not None:
                imfc_climo_ds.close()
    else:
        print("All recent available 0.25° ensemble cycles are already cached.")

    # Second independent pass: check if 9km (0.1°) deterministic is ready for any cached run
    all_runs = sorted([
        d for d in os.listdir(RUNS_DIR)
        if (RUNS_DIR / d).is_dir() and read_cycle_status(d).get("ens_complete")
    ])
    for cycle_id in all_runs:
        status = read_cycle_status(cycle_id)
        if status.get("det_complete"):
            continue

        init_dt = datetime.strptime(cycle_id, "%Y%m%d_%H").replace(tzinfo=timezone.utc)
        periods = build_synoptic_periods(init_dt)
        req_end_step = periods[-1]["f_end"]

        if is_ecmwf_step_ready(init_dt.strftime("%Y%m%d"), init_dt.hour, "oper", "fc", req_end_step, resol="0p1"):
            process_deterministic_9km_cycle(init_dt)
        else:
            print(f"9km (0.1°) deterministic not yet ready through F{req_end_step:03d} for {cycle_id} (will check next run).")

    update_manifest_and_html()
    print("\nBatch production, manifest, and HTML viewer update complete!")


if __name__ == "__main__":
    run_production()
