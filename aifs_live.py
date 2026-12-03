"""
Live ECMWF AIFS Single + AIFS-ENS 0.25° QPF fetcher and v4 residual nudger feature builder.
Designed for bit-for-bit parity with the v4_aifs Colab training pipeline across all 00/06/12/18Z cycles.
"""

from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import eccodes
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import maximum_filter, uniform_filter
from urllib3.util.retry import Retry

CLOUD_MIRRORS: List[str] = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]

AIFS_RAW_FEATURE_NAMES: List[str] = [
    "aifs_ens_qpf6h_mean",
    "aifs_ens_qpf6h_p90",
    "aifs_ens_qpf6h_std",
    "aifs_ens_qpf6h_prob_050",
    "aifs_ens_qpf6h_prob_100",
    "aifs_ens_qpf6h_prob_150",
    "aifs_ens_qpf6h_150km_max",
    "aifs_ens_qpf6h_150km_mean",
    "aifs_ens_qpf24h_mean",
    "aifs_ens_qpf24h_p90",
    "aifs_ens_qpf24h_prob_100",
    "aifs_ens_qpf24h_prob_200",
    "aifs_ens_qpf24h_150km_max",
    "aifs_ens_qpf24h_150km_mean",
    "aifs_sng_qpf6h_50km",
    "aifs_sng_qpf6h_150km",
    "aifs_sng_qpf24h_50km",
    "aifs_sng_qpf24h_150km",
]

# 50-km (r=2) and 150-km (r=6) circular footprints at 0.25° matching IFS & AIFS training
_y50, _x50 = np.ogrid[-2:3, -2:3]
_FP_50KM_2D = ((_x50**2 + _y50**2) <= 4).astype(np.uint8)
_FP_50KM_3D = _FP_50KM_2D[np.newaxis, :, :]

_y150, _x150 = np.ogrid[-6:7, -6:7]
_FP_150KM_2D = ((_x150**2 + _y150**2) <= 36).astype(np.uint8)

_GRID_IDX_CACHE: Dict[Tuple, Tuple[int, int, np.ndarray, np.ndarray]] = {}


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=5,
        connect=3,
        read=3,
        status=5,
        backoff_factor=0.8,
        status_forcelist=[408, 429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(pool_connections=24, pool_maxsize=24, max_retries=retry)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "ECMWF-ERO-ML-AIFS-Live/4.0"})
    return s


def _build_aifs_urls(base_url: str, date_str: str, cycle_hr: int, model: str, step: int) -> Tuple[str, str]:
    hh = f"{cycle_hr:02d}"
    if model == "aifs-single":
        grib = f"{base_url}/{date_str}/{hh}z/aifs-single/0p25/oper/{date_str}{hh}0000-{step}h-oper-fc.grib2"
    elif model == "aifs-ens-pf":
        grib = f"{base_url}/{date_str}/{hh}z/aifs-ens/0p25/enfo/{date_str}{hh}0000-{step}h-enfo-pf.grib2"
    else:
        raise ValueError(f"Unsupported AIFS model stream: {model}")
    return grib, grib[:-6] + ".index"


def is_aifs_cycle_ready(init_dt: datetime, req_end_step: int, session: Optional[requests.Session] = None) -> bool:
    """Checks via HTTP HEAD whether both aifs-single and aifs-ens-pf exist through req_end_step."""
    http = session or _make_session()
    date_str = init_dt.strftime("%Y%m%d")
    cycle_hr = init_dt.hour
    for model in ("aifs-single", "aifs-ens-pf"):
        found = False
        for base_url in CLOUD_MIRRORS:
            _, idx_url = _build_aifs_urls(base_url, date_str, cycle_hr, model, req_end_step)
            try:
                r = http.head(idx_url, timeout=10)
                if r.status_code == 200:
                    found = True
                    break
            except Exception:
                continue
        if not found:
            return False
    return True


def _coalesce_ranges(raw_ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not raw_ranges:
        return []
    raw_ranges.sort()
    out = [raw_ranges[0]]
    for s, e in raw_ranges[1:]:
        ps, pe = out[-1]
        if s <= pe + 1:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def _get_conus_indexer(gid: int, target_lats: np.ndarray, target_lons: np.ndarray) -> Tuple[int, int, np.ndarray, np.ndarray]:
    nj = int(eccodes.codes_get(gid, "Nj"))
    ni = int(eccodes.codes_get(gid, "Ni"))
    lat0 = round(float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")), 3)
    lon0 = round(float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")), 3)
    key = (nj, ni, lat0, lon0, len(target_lats), len(target_lons), round(float(target_lats[0]), 3), round(float(target_lons[0]), 3))
    if key in _GRID_IDX_CACHE:
        return _GRID_IDX_CACHE[key]

    lats_2d = eccodes.codes_get_array(gid, "latitudes").astype(np.float32).reshape(nj, ni)
    lons_2d = eccodes.codes_get_array(gid, "longitudes").astype(np.float32).reshape(nj, ni)
    lats_1d = lats_2d[:, 0]
    lons_1d = np.where(lons_2d[0, :] > 180.0, lons_2d[0, :] - 360.0, lons_2d[0, :])

    iy = np.array([int(np.argmin(np.abs(lats_1d - la))) for la in target_lats], dtype=np.intp)
    ix = np.array([int(np.argmin(np.abs(lons_1d - lo))) for lo in target_lons], dtype=np.intp)
    if np.max(np.abs(lats_1d[iy] - target_lats)) > 0.02 or np.max(np.abs(lons_1d[ix] - target_lons)) > 0.02:
        raise RuntimeError("AIFS 0.25° grid coordinates do not align with IFS CONUS grid.")
    _GRID_IDX_CACHE[key] = (nj, ni, iy, ix)
    return _GRID_IDX_CACHE[key]


def _fetch_tp_bytes(
    http: requests.Session,
    date_str: str,
    cycle_hr: int,
    model: str,
    step: int,
    max_member: Optional[int] = None,
    range_workers: int = 4,
) -> bytes:
    last_err = None
    for base_url in CLOUD_MIRRORS:
        grib_url, idx_url = _build_aifs_urls(base_url, date_str, cycle_hr, model, step)
        try:
            r_idx = http.get(idx_url, timeout=15)
            if r_idx.status_code != 200:
                continue

            raw_ranges: List[Tuple[int, int]] = []
            for ln in r_idx.text.strip().splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("param") != "tp":
                    continue
                if max_member is not None:
                    num = int(rec.get("number", 0))
                    if not (1 <= num <= max_member):
                        continue
                off = int(rec["_offset"])
                raw_ranges.append((off, off + int(rec["_length"]) - 1))

            if not raw_ranges:
                continue

            ranges = _coalesce_ranges(raw_ranges)

            def _get_rng(pair: Tuple[int, int]) -> bytes:
                s, e = pair
                rb = http.get(grib_url, headers={"Range": f"bytes={s}-{e}"}, timeout=35)
                if rb.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {rb.status_code} on {grib_url} [{s}-{e}]")
                return rb.content

            if len(ranges) == 1:
                chunks = [_get_rng(ranges[0])]
            else:
                with ThreadPoolExecutor(max_workers=range_workers) as rpool:
                    chunks = list(rpool.map(_get_rng, ranges))
            return b"".join(chunks)
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Failed fetching {model} {date_str} {cycle_hr:02d}Z F{step:03d}: {last_err}")


def _decode_tp_conus_inches(
    raw_bytes: bytes,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    expect_members: Optional[int] = None,
) -> np.ndarray:
    """Decodes AIFS tp GRIB2 bytes directly into CONUS (n_lat, n_lon) or (M, n_lat, n_lon) in INCHES."""
    n_lat, n_lon = len(target_lats), len(target_lons)
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = tf.name

    out = None
    try:
        with open(tmp_path, "rb") as f:
            if expect_members is not None:
                out = np.full((expect_members, n_lat, n_lon), np.nan, dtype=np.float32)
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    nj, ni, iy, ix = _get_conus_indexer(gid, target_lats, target_lons)
                    units = str(eccodes.codes_get(gid, "units")).lower()
                    vals = eccodes.codes_get_values(gid).astype(np.float32).reshape(nj, ni)
                    sub = vals[np.ix_(iy, ix)]

                    # AIFS open-data tp is kg m**-2 (= mm); convert to inches
                    if ("kg" in units) or ("mm" in units) or ("m**-2" in units):
                        sub_in = sub / 25.4
                    else:
                        sub_in = sub * 39.3701

                    if expect_members is None:
                        out = sub_in.astype(np.float32)
                        break
                    else:
                        m_num = int(eccodes.codes_get(gid, "perturbationNumber"))
                        if 1 <= m_num <= expect_members:
                            out[m_num - 1] = sub_in
                finally:
                    eccodes.codes_release(gid)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if out is None or np.isnan(out).any():
        raise RuntimeError(f"Incomplete AIFS tp decode (expect_members={expect_members})")
    return out


def fetch_live_aifs_periods(
    init_dt: datetime,
    periods: List[dict],
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    conus_mask: np.ndarray,
    n_members: int = 20,
    step_workers: int = 4,
) -> Optional[Dict[str, Dict[str, np.ndarray]]]:
    """
    Fetches 6-hourly AIFS Single + AIFS-ENS (members 1..n_members) QPF across all 5
    synoptic 12Z–12Z periods for any 00/06/12/18Z cycle.

    Returns:
        dict mapping period['id'] ('p1'..'p5') -> {feature_name: 1D CONUS land float32 array},
        or None if AIFS data is unavailable/incomplete (allowing graceful fallback to v3).
    """
    http = _make_session()
    req_end_step = max(int(p["f_end"]) for p in periods)
    if not is_aifs_cycle_ready(init_dt, req_end_step, session=http):
        return None

    date_str = init_dt.strftime("%Y%m%d")
    cycle_hr = init_dt.hour
    steps_6h = sorted({
        st
        for p in periods
        for st in range(int(p["f_start"]), int(p["f_end"]) + 1, 6)
    })

    def _fetch_one_step(step: int) -> Tuple[int, np.ndarray, np.ndarray]:
        b_sng = _fetch_tp_bytes(http, date_str, cycle_hr, "aifs-single", step, max_member=None)
        b_ens = _fetch_tp_bytes(http, date_str, cycle_hr, "aifs-ens-pf", step, max_member=n_members)
        arr_sng = _decode_tp_conus_inches(b_sng, target_lats, target_lons, expect_members=None)
        arr_ens = _decode_tp_conus_inches(b_ens, target_lats, target_lons, expect_members=n_members)
        return step, arr_sng, arr_ens

    try:
        # Warm up grid indexer once on main thread before spawning worker threads
        s0_first, sng0, ens0 = _fetch_one_step(steps_6h[0])
        sng_by_step = {s0_first: sng0}
        ens_by_step = {s0_first: ens0}

        if len(steps_6h) > 1:
            with ThreadPoolExecutor(max_workers=step_workers) as pool:
                futs = [pool.submit(_fetch_one_step, st) for st in steps_6h[1:]]
                for fut in futs:
                    st, arr_sng, arr_ens = fut.result()
                    sng_by_step[st] = arr_sng
                    ens_by_step[st] = arr_ens
    except Exception as e:
        print(f"Warning: live AIFS fetch failed for {date_str} {cycle_hr:02d}Z ({e}); skipping v4 for this cycle.")
        return None

    n_lat, n_lon = len(target_lats), len(target_lons)
    out_by_period: Dict[str, Dict[str, np.ndarray]] = {}

    for p in periods:
        s0, s1 = int(p["f_start"]), int(p["f_end"])
        q24_sng = np.clip(sng_by_step[s1] - sng_by_step[s0], 0.0, None)
        q24_ens = np.clip(ens_by_step[s1] - ens_by_step[s0], 0.0, None)

        max6_sng = np.zeros((n_lat, n_lon), dtype=np.float32)
        max6_ens = np.zeros((n_members, n_lat, n_lon), dtype=np.float32)
        for st_end in range(s0 + 6, s1 + 1, 6):
            d6_s = np.clip(sng_by_step[st_end] - sng_by_step[st_end - 6], 0.0, None)
            d6_e = np.clip(ens_by_step[st_end] - ens_by_step[st_end - 6], 0.0, None)
            np.maximum(max6_sng, d6_s, out=max6_sng)
            np.maximum(max6_ens, d6_e, out=max6_ens)

        nq6_ens  = maximum_filter(max6_ens, footprint=_FP_50KM_3D, mode="nearest")
        nq24_ens = maximum_filter(q24_ens,  footprint=_FP_50KM_3D, mode="nearest")
        nq6_sng  = maximum_filter(max6_sng, footprint=_FP_50KM_2D, mode="nearest")
        nq24_sng = maximum_filter(q24_sng,  footprint=_FP_50KM_2D, mode="nearest")

        q6_m    = nq6_ens.mean(axis=0)
        q6_p90  = np.percentile(nq6_ens, 90, axis=0).astype(np.float32)
        q6_std  = nq6_ens.std(axis=0)
        q6_p050 = ((nq6_ens >= 0.50).mean(axis=0) * 100.0).astype(np.float32)
        q6_p100 = ((nq6_ens >= 1.00).mean(axis=0) * 100.0).astype(np.float32)
        q6_p150 = ((nq6_ens >= 1.50).mean(axis=0) * 100.0).astype(np.float32)
        q6_150x = maximum_filter(q6_m, footprint=_FP_150KM_2D, mode="nearest")
        q6_150m = uniform_filter(q6_m, size=13, mode="nearest")

        q24_m    = nq24_ens.mean(axis=0)
        q24_p90  = np.percentile(nq24_ens, 90, axis=0).astype(np.float32)
        q24_p100 = ((nq24_ens >= 1.00).mean(axis=0) * 100.0).astype(np.float32)
        q24_p200 = ((nq24_ens >= 2.00).mean(axis=0) * 100.0).astype(np.float32)
        q24_150x = maximum_filter(q24_m, footprint=_FP_150KM_2D, mode="nearest")
        q24_150m = uniform_filter(q24_m, size=13, mode="nearest")

        sng6_150  = maximum_filter(nq6_sng,  footprint=_FP_150KM_2D, mode="nearest")
        sng24_150 = maximum_filter(nq24_sng, footprint=_FP_150KM_2D, mode="nearest")

        grids_18 = [
            q6_m, q6_p90, q6_std, q6_p050, q6_p100, q6_p150, q6_150x, q6_150m,
            q24_m, q24_p90, q24_p100, q24_p200, q24_150x, q24_150m,
            nq6_sng, sng6_150, nq24_sng, sng24_150,
        ]
        out_by_period[p["id"]] = {
            nm: g2d[conus_mask].astype(np.float32)
            for nm, g2d in zip(AIFS_RAW_FEATURE_NAMES, grids_18)
        }

    return out_by_period


def compute_ffei_approx(
    pw_mean: np.ndarray,
    pw_climo_p90: np.ndarray,
    imfc_mean: np.ndarray,
    imfc_persist_prob: np.ndarray,
    icfc_mean: np.ndarray,
) -> np.ndarray:
    """Exact train-serve parity QPF-free FFEI proxy from ensemble summary fields."""
    m_climo = np.clip(pw_mean / np.maximum(pw_climo_p90, 0.25), 0.0, 1.6)
    m_abs   = np.clip(pw_mean / 1.50, 0.4, 1.5)
    term_m  = 0.5 * m_climo + 0.5 * m_abs
    term_t_mfc = np.clip(imfc_mean / 20.0, 0.0, 2.0) * (1.0 + 0.25 * np.clip(imfc_persist_prob / 100.0, 0.0, 1.0))
    term_t_cfc = np.clip(0.15 + 0.85 * np.sqrt(np.maximum(icfc_mean, 0.0) / 3.0), 0.15, 2.20)
    return ((term_m ** 0.60) * (term_t_mfc ** 0.65) * (term_t_cfc ** 1.15)).astype(np.float32)


def build_v4_feature_matrix(
    aifs_feat_map: Dict[str, np.ndarray],
    ifs_feat_dict: Dict[str, np.ndarray],
    ffg6h_land: np.ndarray,
    v3_raw_logit: np.ndarray,
    lead_day: int,
    v4_feature_names: List[str],
) -> np.ndarray:
    """
    Assembles the exact 25-column v4_aifs residual nudger matrix ordered by
    data/models_v4_aifs/model_meta.json.
    """
    n_land = len(v3_raw_logit)

    ae_q6_m     = aifs_feat_map["aifs_ens_qpf6h_mean"]
    ae_q6_p90   = aifs_feat_map["aifs_ens_qpf6h_p90"]
    ae_q6_std   = aifs_feat_map["aifs_ens_qpf6h_std"]
    ae_q6_p050  = aifs_feat_map["aifs_ens_qpf6h_prob_050"]
    ae_q6_p100  = aifs_feat_map["aifs_ens_qpf6h_prob_100"]
    ae_q6_150x  = aifs_feat_map["aifs_ens_qpf6h_150km_max"]
    ae_q24_m    = aifs_feat_map["aifs_ens_qpf24h_mean"]
    ae_q24_p90  = aifs_feat_map["aifs_ens_qpf24h_p90"]
    ae_q24_150x = aifs_feat_map["aifs_ens_qpf24h_150km_max"]
    ae_q24_150m = aifs_feat_map["aifs_ens_qpf24h_150km_mean"]
    as_q24_50   = aifs_feat_map["aifs_sng_qpf24h_50km"]

    ifs_q24_m   = ifs_feat_dict["qpf24h_mean"].astype(np.float32)
    ifs_q24_p90 = ifs_feat_dict["qpf24h_p90"].astype(np.float32)
    ifs_cape_m  = ifs_feat_dict["cape_mean"].astype(np.float32)
    ifs_cape_90 = ifs_feat_dict["cape_p90"].astype(np.float32)

    ffei_app = compute_ffei_approx(
        ifs_feat_dict["pw_mean"].astype(np.float32),
        ifs_feat_dict["pw_climo_p90"].astype(np.float32),
        ifs_feat_dict["imfc_mean"].astype(np.float32),
        ifs_feat_dict["imfc_persist_prob"].astype(np.float32),
        ifs_feat_dict["icfc_mean"].astype(np.float32),
    )

    f6 = ffg6h_land.astype(np.float32)
    f6_safe = np.where(np.isfinite(f6), np.maximum(f6, 0.25), np.nan).astype(np.float32)

    all_v4 = {
        "aifs_ens_qpf6h_mean":        ae_q6_m,
        "aifs_ens_qpf6h_p90":         ae_q6_p90,
        "aifs_ens_qpf6h_std":         ae_q6_std,
        "aifs_ens_qpf6h_prob_050":    ae_q6_p050,
        "aifs_ens_qpf6h_prob_100":    ae_q6_p100,
        "aifs_ens_qpf6h_150km_max":   ae_q6_150x,
        "aifs_ens_qpf24h_mean":       ae_q24_m,
        "aifs_ens_qpf24h_p90":        ae_q24_p90,
        "aifs_ens_qpf24h_150km_max":  ae_q24_150x,
        "aifs_sng_qpf24h_50km":       as_q24_50,
        "aifs_minus_ifs_qpf24h":      (ae_q24_m - ifs_q24_m).astype(np.float32),
        "aifs_to_ifs_qpf24h_mean":    ((ae_q24_m + 0.05) / (ifs_q24_m + 0.05)).astype(np.float32),
        "aifs_to_ifs_qpf24h_p90":     ((ae_q24_p90 + 0.05) / (ifs_q24_p90 + 0.05)).astype(np.float32),
        "aifs_sng_to_ifs_qpf24h":     ((as_q24_50 + 0.05) / (ifs_q24_m + 0.05)).astype(np.float32),
        "aifs_axis_focus_24h":        (ae_q24_m / (ae_q24_150m + 0.05)).astype(np.float32),
        "aifs_qpf6h_x_logcape_p90":   (ae_q6_p90 * np.log1p(np.maximum(ifs_cape_90, 0.0))).astype(np.float32),
        "aifs_qpf24h_x_logcape_mean": (ae_q24_m * np.log1p(np.maximum(ifs_cape_m, 0.0))).astype(np.float32),
        "aifs_qpf6h_x_ffei":          (ae_q6_m * ffei_app).astype(np.float32),
        "aifs_qpf6h_to_ffg6h":        (ae_q6_m / f6_safe).astype(np.float32),
        "aifs_qpf24h_to_ffg6h":       (ae_q24_m / f6_safe).astype(np.float32),
        "v3_raw_logit":               v3_raw_logit.astype(np.float32),
        "lead_day":                   np.full(n_land, float(lead_day), dtype=np.float32),
        "ifs_qpf24h_mean":            ifs_q24_m,
        "ffei_approx":                ffei_app,
        "ifs_cape_p90":               ifs_cape_90,
    }

    cols = []
    for nm in v4_feature_names:
        if nm not in all_v4:
            raise KeyError(f"Feature '{nm}' required by v4 model_meta.json not found in AIFS/IFS feature map.")
        cols.append(all_v4[nm])

    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
