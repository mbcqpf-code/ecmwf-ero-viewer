"""
Live IEM 5 km Flash Flood Guidance (FFG) fetcher, 0.25° regridder, and v3 feature builder.
Designed for bit-for-bit parity with the v3_ffg Colab training pipeline.
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import eccodes
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import gaussian_filter
from urllib3.util.retry import Retry

FFG_FEATURE_NAMES: List[str] = [
    "ffg3h",
    "ffg6h",
    "ffg6h_to_3h_ratio",
    "qpf3h_mean_to_ffg3h",
    "qpf3h_p90_to_ffg3h",
    "qpf3h_150max_to_ffg3h",
    "qpf24h_mean_to_ffg6h",
    "qpf24h_p90_to_ffg6h",
]


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=3,
        connect=2,
        read=2,
        status=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "ECMWF-ERO-ML-Live/3.0"})
    return s


def _infer_duration_hours(gid: int) -> Optional[int]:
    for key in ("lengthOfTimeRange", "endStep"):
        try:
            v = int(eccodes.codes_get(gid, key))
            if v in (1, 3, 6, 12, 24):
                return v
        except Exception:
            pass
    try:
        sr = str(eccodes.codes_get(gid, "stepRange"))
        if "-" in sr:
            a, b = sr.split("-", 1)
            diff = int(b) - int(a)
            if diff in (1, 3, 6, 12, 24):
                return diff
        elif sr.isdigit() and int(sr) in (1, 3, 6, 12, 24):
            return int(sr)
    except Exception:
        pass
    return None


def _regrid_5km_to_0p25(
    vals_1d: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
) -> np.ndarray:
    n_lat, n_lon = len(target_lats), len(target_lons)
    lat_step = float(target_lats[1] - target_lats[0])  # Handles descending (-0.25) or ascending (+0.25)
    lon_step = float(target_lons[1] - target_lons[0])

    slon = np.where(src_lons > 180.0, src_lons - 360.0, src_lons)
    iy = np.rint((src_lats - float(target_lats[0])) / lat_step).astype(np.int32)
    ix = np.rint((slon - float(target_lons[0])) / lon_step).astype(np.int32)

    valid = (
        (iy >= 0) & (iy < n_lat)
        & (ix >= 0) & (ix < n_lon)
        & np.isfinite(vals_1d)
        & (vals_1d > 0.01)
        & (vals_1d < 35.0)
    )
    if not valid.any():
        return np.full((n_lat, n_lon), np.nan, dtype=np.float32)

    flat_idx = iy[valid] * n_lon + ix[valid]
    val_v = vals_1d[valid].astype(np.float64)
    sums = np.bincount(flat_idx, weights=val_v, minlength=n_lat * n_lon)
    cnts = np.bincount(flat_idx, minlength=n_lat * n_lon)
    out = np.full(n_lat * n_lon, np.nan, dtype=np.float32)
    ok = cnts > 0
    out[ok] = (sums[ok] / cnts[ok]).astype(np.float32)
    return out.reshape(n_lat, n_lon)


def _smooth_nan_land(
    grid_2d: np.ndarray,
    conus_mask: np.ndarray,
    sigma: float = 0.75,
) -> np.ndarray:
    valid = conus_mask & np.isfinite(grid_2d)
    if sigma <= 0.0 or not valid.any():
        return np.where(valid, grid_2d, np.nan).astype(np.float32)
    w = valid.astype(np.float32)
    v = np.where(valid, grid_2d, 0.0).astype(np.float32)
    num = gaussian_filter(v * w, sigma=sigma, mode="constant", cval=0.0)
    den = gaussian_filter(w, sigma=sigma, mode="constant", cval=0.0)
    return np.where(valid & (den > 1e-5), num / np.maximum(den, 1e-5), np.nan).astype(np.float32)


def _decode_5kmffg_bytes(
    raw_bytes: bytes,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
) -> Dict[int, np.ndarray]:
    out_grids: Dict[int, np.ndarray] = {}
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = tf.name

    try:
        with open(tmp_path, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    dur = _infer_duration_hours(gid)
                    if dur not in (3, 6) or dur in out_grids:
                        continue
                    units = str(eccodes.codes_get(gid, "units")).lower()
                    miss_val = float(eccodes.codes_get(gid, "missingValue"))
                    vals = eccodes.codes_get_values(gid).astype(np.float32)
                    vals = np.where((vals == miss_val) | (vals > 1e10) | (vals < 0), np.nan, vals)

                    fin = vals[np.isfinite(vals) & (vals > 0)]
                    med_raw = float(np.median(fin)) if fin.size else np.nan
                    if ("mm" in units) or ("kg" in units) or ("m**-2" in units) or (np.isfinite(med_raw) and med_raw > 12.0):
                        vals_in = vals / 25.4
                    else:
                        vals_in = vals

                    src_lats = eccodes.codes_get_array(gid, "latitudes").astype(np.float32)
                    src_lons = eccodes.codes_get_array(gid, "longitudes").astype(np.float32)
                    out_grids[dur] = _regrid_5km_to_0p25(vals_in, src_lats, src_lons, target_lats, target_lons)
                finally:
                    eccodes.codes_release(gid)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return out_grids


def fetch_live_ffg_0p25(
    init_dt: datetime,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    conus_mask: np.ndarray,
    smooth_sigma: float = 0.75,
    max_lookback_hours: int = 36,
) -> Tuple[str, np.ndarray, np.ndarray]:
    """
    Fetches the freshest IEM 5kmffg GRIB2 at or before init_dt, regrids to 0.25° CONUS,
    and applies NaN-safe Gaussian smoothing matching v3_ffg training.

    Returns:
        (ffg_timestamp_str, ffg3h_land, ffg6h_land)
        Falls back gracefully to ("MISSING", NaNs, NaNs) if IEM is unreachable.
    """
    n_land = int(conus_mask.sum())
    nan_land = np.full(n_land, np.nan, dtype=np.float32)

    anchor = init_dt.replace(hour=(init_dt.hour // 6) * 6, minute=0, second=0, microsecond=0)
    session = _make_session()

    for h_back in range(0, max_lookback_hours + 1, 6):
        cand = anchor - timedelta(hours=h_back)
        url = (
            f"https://mesonet.agron.iastate.edu/archive/data/"
            f"{cand:%Y/%m/%d}/model/ffg/5kmffg_{cand:%Y%m%d%H}.grib2"
        )
        try:
            r = session.get(url, timeout=18)
            if r.status_code == 200 and len(r.content) > 5000:
                grids = _decode_5kmffg_bytes(r.content, target_lats, target_lons)
                if 3 in grids and 6 in grids:
                    f3 = _smooth_nan_land(grids[3], conus_mask, smooth_sigma)[conus_mask]
                    f6 = _smooth_nan_land(grids[6], conus_mask, smooth_sigma)[conus_mask]
                    return cand.strftime("%Y-%m-%d %HZ"), f3.astype(np.float32), f6.astype(np.float32)
        except Exception:
            continue

    return "MISSING", nan_land, nan_land


def build_v3_feature_matrix(
    X_v2: np.ndarray,
    v2_feature_names: List[str],
    v3_feature_names: List[str],
    ffg3h_land: np.ndarray,
    ffg6h_land: np.ndarray,
) -> np.ndarray:
    """
    Appends the 8 v3_ffg columns to an existing (n_land, 56) v2 feature matrix
    and enforces exact column ordering from data/models_v3_ffg/model_meta.json.
    """
    v2_idx = {nm: i for i, nm in enumerate(v2_feature_names)}
    q3_m   = X_v2[:, v2_idx["qpf3h_mean"]].astype(np.float32)
    q3_p90 = X_v2[:, v2_idx["qpf3h_p90"]].astype(np.float32)
    q3_150 = X_v2[:, v2_idx["qpf3h_150km_max"]].astype(np.float32)
    q24_m  = X_v2[:, v2_idx["qpf24h_mean"]].astype(np.float32)
    q24_90 = X_v2[:, v2_idx["qpf24h_p90"]].astype(np.float32)

    f3 = ffg3h_land.astype(np.float32)
    f6 = ffg6h_land.astype(np.float32)
    f3_safe = np.where(np.isfinite(f3), np.maximum(f3, 0.25), np.nan).astype(np.float32)
    f6_safe = np.where(np.isfinite(f6), np.maximum(f6, 0.25), np.nan).astype(np.float32)

    ffg_map = {
        "ffg3h":                 f3,
        "ffg6h":                 f6,
        "ffg6h_to_3h_ratio":     (f6 / f3_safe).astype(np.float32),
        "qpf3h_mean_to_ffg3h":   (q3_m / f3_safe).astype(np.float32),
        "qpf3h_p90_to_ffg3h":    (q3_p90 / f3_safe).astype(np.float32),
        "qpf3h_150max_to_ffg3h": (q3_150 / f3_safe).astype(np.float32),
        "qpf24h_mean_to_ffg6h":  (q24_m / f6_safe).astype(np.float32),
        "qpf24h_p90_to_ffg6h":   (q24_90 / f6_safe).astype(np.float32),
    }

    cols = []
    for nm in v3_feature_names:
        if nm in v2_idx:
            cols.append(X_v2[:, v2_idx[nm]])
        elif nm in ffg_map:
            cols.append(ffg_map[nm])
        else:
            raise KeyError(f"Feature '{nm}' required by v3 model_meta.json not found in v2 or FFG maps.")

    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
