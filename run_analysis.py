from __future__ import annotations
import argparse
import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.interpolate import UnivariateSpline
import xgboost as xgb
import shap
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc, brier_score_loss
from sklearn.calibration import calibration_curve
import yaml

CFG = {}
BOOTSTRAP_RESULTS = {}
XGB_EVAL_RESULTS = {}
LOGGER = logging.getLogger("hw_o3_analysis")

def _resolve_path(value, root):
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()

def load_configuration(config_path):
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    root = config_path.parent
    files = raw["files"]
    model = raw["model"]
    bootstrap = raw["bootstrap"]
    sensitivity = raw["sensitivity"]
    domain = raw["domain"]
    variables = raw["variables"]
    xgb_settings = model["xgboost"]
    hstar_settings = model["hstar_curve"]
    model_masks = {key: str(_resolve_path(value, root)) for key, value in files["model_masks"].items()}
    gam_masks = {key: str(_resolve_path(value, root)) for key, value in files["gam_masks"].items()}
    out_dir = _resolve_path(raw.get("output_dir", "results"), root)
    cfg = {
        "ROOT": root, "OUT_DIR": out_dir, "PERIOD_START": str(raw["period"]["start"]),
        "PERIOD_END": str(raw["period"]["end"]), "LAT_MIN": domain["lat_min"],
        "LAT_MAX": domain["lat_max"], "LON_MIN": domain["lon_min"],
        "LON_MAX": domain["lon_max"], "hw_mask_files": model_masks,
        "hw_mask_var": variables.get("model_mask"), "gam_mask_files": gam_masks,
        "gam_mask_var": variables.get("gam_mask"),
        "o3_nc": str(_resolve_path(files["ozone"], root)), "o3_var": variables["ozone"],
        "t2m_nc": str(_resolve_path(files["t2m"], root)),
        "q_sfc_nc": str(_resolve_path(files["specific_humidity"], root)),
        "tw_nc": str(_resolve_path(files["wet_bulb_temperature"], root)),
        "VPD_nc": str(_resolve_path(files["vpd"], root)),
        "blh_nc": str(_resolve_path(files["blh"], root)),
        "ssr_nc": str(_resolve_path(files["ssr"], root)),
        "tcc_nc": str(_resolve_path(files["tcc"], root)),
        "u10_nc": str(_resolve_path(files["u10"], root)),
        "v10_nc": str(_resolve_path(files["v10"], root)),
        "swvl1_nc": str(_resolve_path(files["swvl1"], root)),
        "sshf_nc": str(_resolve_path(files["sshf"], root)),
        "slhf_nc": str(_resolve_path(files["slhf"], root)),
        "varnames": variables, "dim_map": {"time": ["time", "valid_time"], "lat": ["lat", "latitude"], "lon": ["lon", "longitude"]},
        "O3_THR": float(model["ozone_threshold"]), "BASE_FEATURES": list(model["features"]),
        "NEG_PER_POS": int(model["negative_per_positive"]), "NEG_CAP_PER_DAY": model["negative_cap_per_day"],
        "NEG_IF_NO_POS_PER_DAY": int(model["negative_if_no_positive_day"]),
        "RNG_SEED": int(model["random_seed"]), "SPLIT": tuple(model["split"]),
        "PLOT_SUBSAMPLE": int(model["shap_reference_sample"]),
        "XGB_PARAMS": {key: value for key, value in xgb_settings.items()
                       if key not in {"num_boost_round", "early_stopping_rounds"}},
        "NUM_BOOST_ROUND": int(xgb_settings["num_boost_round"]),
        "EARLY_STOPPING_ROUNDS": int(xgb_settings["early_stopping_rounds"]),
        "HSTAR_N_BINS": int(hstar_settings["n_bins"]),
        "HSTAR_MIN_COUNT": int(hstar_settings["min_count"]),
        "HSTAR_SMOOTH_SCALE": float(hstar_settings["smooth_scale"]),
        "FLIP_FLUX_TO_UPWARD_POS": bool(model["flux_upward_positive"]),
        "RUN_CURVE_SENSITIVITY": bool(sensitivity["curve_fitting"]),
        "RUN_SAMPLING_SENSITIVITY": bool(sensitivity["training_sampling"]),
        "RUN_MODEL_CONFIG_SENSITIVITY": bool(sensitivity["model_configuration"]),
        "RUN_FEATURE_GROUP_SENSITIVITY": bool(sensitivity["feature_groups"]),
        "RUN_BLOCK_BOOTSTRAP": bool(bootstrap["enabled"]),
        "BOOTSTRAP_REPS": int(bootstrap["replicates"]),
        "BOOTSTRAP_BLOCK_DAYS": int(bootstrap["block_days"]),
        "SENSITIVITY_NEG_RATIOS": list(sensitivity["negative_ratios"]),
        "SENSITIVITY_SEEDS": list(sensitivity["seeds"]),
        "MODEL_CONFIG_VARIANTS": sensitivity["model_variants"],
        "FEATURE_GROUP_VARIANTS": sensitivity["feature_groups_to_drop"],
        "SAVE_MODELS": bool(raw["outputs"].get("save_models", True)),
        "RUN_GAM": bool(raw["analyses"].get("gam", True)),
        "RUN_HSTAR": bool(raw["analyses"].get("hstar", True)),
        "RUN_VPD_EXCLUSION": bool(raw["analyses"].get("vpd_exclusion", False)),
        "GAM_FIT_MODE": str(raw["gam"]["fit_mode"]).upper(),
        "GAM_MAX_SAMPLES": int(raw["gam"]["max_samples"]),
        "GAM_RANDOM_SEED": int(raw["gam"]["random_seed"]),
        "GAM_CLIP_PERCENTILES": tuple(raw["gam"]["clip_percentiles"]),
        "GAM_MASK_THRESHOLD": float(raw["gam"]["mask_threshold"]),
        "GAM_LAM_GRID": np.asarray(raw["gam"].get("lam_grid", np.logspace(-3, 3, 11)), dtype=float),
        "GAM_LAM_RANDOM_CANDIDATES": int(raw["gam"].get("lam_random_candidates", 40)),
        "GAM_LAM_RANDOM_SEED": int(raw["gam"].get("lam_random_seed", 42)),
        "GAM_LAM_MIN": float(raw["gam"].get("lam_min", 1e-3)),
        "GAM_LAM_MAX": float(raw["gam"].get("lam_max", 1e3)),
        "SHOW_PLOTS": False,
    }
    if not set(cfg["BASE_FEATURES"]).issubset({"q", "blh", "ssr", "tcc", "u10", "v10", "VPD", "swvl1", "sshf", "slhf"}):
        raise ValueError("The configured feature list contains unsupported or unexpected variables.")
    if "q" not in cfg["BASE_FEATURES"]:
        raise ValueError("The feature list must include q because H* is calculated from q SHAP values.")
    if cfg["RUN_VPD_EXCLUSION"] and "VPD" not in cfg["BASE_FEATURES"]:
        raise ValueError("VPD exclusion requires VPD in the baseline feature list.")
    if cfg["BOOTSTRAP_BLOCK_DAYS"] < 1 or cfg["BOOTSTRAP_REPS"] < 1:
        raise ValueError("Bootstrap block_days and replicates must be positive.")
    if cfg["GAM_FIT_MODE"] not in {"HW", "O3"}:
        raise ValueError("gam.fit_mode must be either 'HW' or 'O3'.")
    if cfg["GAM_LAM_GRID"].ndim != 1 or cfg["GAM_LAM_GRID"].size < 2 or not np.all(np.isfinite(cfg["GAM_LAM_GRID"])) or np.any(cfg["GAM_LAM_GRID"] <= 0):
        raise ValueError("gam.lam_grid must contain at least two finite, positive values.")
    if cfg["GAM_LAM_RANDOM_CANDIDATES"] < 1 or not (0 < cfg["GAM_LAM_MIN"] < cfg["GAM_LAM_MAX"]):
        raise ValueError("GAM random-search settings are invalid.")
    return cfg, raw

def validate_input_files():
    required = []
    if CFG["RUN_GAM"]:
        required.extend(CFG["gam_mask_files"].values())
        required.extend([CFG["o3_nc"], CFG["q_sfc_nc"], CFG["t2m_nc"], CFG["ssr_nc"], CFG["u10_nc"], CFG["v10_nc"], CFG["blh_nc"]])
    if CFG["RUN_HSTAR"]:
        required.extend(CFG["hw_mask_files"].values())
        required.extend([CFG[key] for key in ("o3_nc", "t2m_nc", "tw_nc", "q_sfc_nc", "VPD_nc", "blh_nc", "ssr_nc", "tcc_nc", "u10_nc", "v10_nc", "swvl1_nc", "sshf_nc", "slhf_nc")])
    missing = sorted({str(path) for path in required if not Path(path).is_file()})
    if missing:
        message = "Input files are missing:\n" + "\n".join(missing)
        raise FileNotFoundError(message)
    if not CFG["RUN_GAM"] and not CFG["RUN_HSTAR"]:
        raise ValueError("At least one of analyses.gam or analyses.hstar must be enabled.")
    if CFG["RUN_VPD_EXCLUSION"] and not CFG["RUN_HSTAR"]:
        raise ValueError("VPD exclusion requires analyses.hstar: true.")

def _prepare_output_dirs():
    for name in ("figures", "models"):
        (Path(CFG["OUT_DIR"]) / name).mkdir(parents=True, exist_ok=True)

def _save_figure(fig, name):
    out = Path(CFG["OUT_DIR"]) / "figures"
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    if CFG.get("SHOW_PLOTS", False):
        plt.show()
    plt.close(fig)

def _rename_dims(da: xr.DataArray, dim_map: Dict[str, List[str]]) -> xr.DataArray:
    ren = {}
    for std, candidates in dim_map.items():
        for nm in candidates:
            if nm in da.dims:
                ren[nm] = std
                break
    if ren:
        da = da.rename(ren)
    return da

def _ensure_lat_asc(da: xr.DataArray) -> xr.DataArray:
    for coord in ("lat", "lon"):
        if coord in da.coords and da[coord].size > 1 and da[coord].values[0] > da[coord].values[-1]:
            da = da.sortby(coord)
    return da

def _subset_bbox(ds: xr.Dataset, lat_min=None, lat_max=None, lon_min=None, lon_max=None) -> xr.Dataset:
    lat_min = CFG["LAT_MIN"] if lat_min is None else lat_min
    lat_max = CFG["LAT_MAX"] if lat_max is None else lat_max
    lon_min = CFG["LON_MIN"] if lon_min is None else lon_min
    lon_max = CFG["LON_MAX"] if lon_max is None else lon_max
    if "lat" in ds.coords:
        ds = ds.sel(lat=slice(lat_min, lat_max))
    if "lon" in ds.coords:
        ds = ds.sel(lon=slice(lon_min, lon_max))
    return ds

def _open_var(path: str, var_hint: Optional[str], dim_map: Dict[str, List[str]]) -> xr.DataArray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with xr.open_dataset(path) as ds:
        if var_hint and var_hint in ds.data_vars:
            name = var_hint
        elif len(ds.data_vars) == 1 or var_hint is None:
            name = next(iter(ds.data_vars))
        else:
            raise KeyError(f"Variable {var_hint!r} not found in {path}; available: {list(ds.data_vars)}")
        da = _rename_dims(ds[name], dim_map)
        da = _ensure_lat_asc(da)
        da = _normalize_time_to_date(da)
        if "time" in da.dims:
            da = da.sel(time=slice(CFG["PERIOD_START"], CFG["PERIOD_END"]))
            if da.sizes["time"] == 0:
                raise ValueError(f"No data in the configured period for {path}")
            years = set(pd.DatetimeIndex(da.time.values).year)
            expected = set(range(pd.Timestamp(CFG["PERIOD_START"]).year, pd.Timestamp(CFG["PERIOD_END"]).year + 1))
            missing_years = sorted(expected - years)
            if missing_years:
                raise ValueError(f"Missing years {missing_years} in {path}")
        if "lat" in da.coords and "lon" in da.coords:
            da = da.sel(lat=slice(CFG["LAT_MIN"], CFG["LAT_MAX"]), lon=slice(CFG["LON_MIN"], CFG["LON_MAX"]))
        da = da.load()
    return da

def _res_of(arr: np.ndarray) -> float:
    if arr.size < 2:
        return np.nan
    return float(np.round(np.abs(arr[1] - arr[0]), 6))

def _interp_to_target_grid(da: xr.DataArray,
                           tgt_lat: xr.DataArray,
                           tgt_lon: xr.DataArray) -> xr.DataArray:
    da_cut = _subset_bbox(da.to_dataset(name="v"))["v"]
    src_lat = np.asarray(da_cut["lat"].values, dtype=float)
    src_lon = np.asarray(da_cut["lon"].values, dtype=float)
    tgt_latv = np.asarray(tgt_lat.values, dtype=float)
    tgt_lonv = np.asarray(tgt_lon.values, dtype=float)

    same_shape = (
        len(src_lat) == len(tgt_latv)
        and len(src_lon) == len(tgt_lonv)
    )
    same_res = (
        np.isclose(_res_of(src_lat), _res_of(tgt_latv), atol=1e-6, rtol=0)
        and np.isclose(_res_of(src_lon), _res_of(tgt_lonv), atol=1e-6, rtol=0)
    )

    coord_tol = 1e-3
    if same_shape and same_res:
        max_lat_diff = float(np.max(np.abs(src_lat - tgt_latv))) if len(src_lat) else 0.0
        max_lon_diff = float(np.max(np.abs(src_lon - tgt_lonv))) if len(src_lon) else 0.0
        if max(max_lat_diff, max_lon_diff) <= coord_tol:
            return da_cut.assign_coords(lat=tgt_latv, lon=tgt_lonv)

    return da_cut.interp(lat=tgt_lat, lon=tgt_lon, method="linear")

def _normalize_time_to_date(da: xr.DataArray) -> xr.DataArray:
    if "time" not in da.dims:
        return da
    dates = pd.to_datetime(da["time"].values).normalize()
    da = da.assign_coords(time=("time", dates)).sortby("time")
    if pd.Index(dates).has_duplicates:
        da = da.groupby("time").mean()
    return da

def _maybe_kelvin_to_c(da: xr.DataArray) -> xr.DataArray:
    if float(da.max()) > 200:
        da = da - 273.15
    return da

def _align_mask_to_target_grid(mask: xr.DataArray,
                              tgt_lat: xr.DataArray,
                              tgt_lon: xr.DataArray) -> xr.DataArray:
    mask = _rename_dims(mask, CFG["dim_map"])
    mask = _ensure_lat_asc(mask)

    same_grid = (
        len(mask["lat"]) == len(tgt_lat)
        and len(mask["lon"]) == len(tgt_lon)
        and np.allclose(mask["lat"].values, tgt_lat.values)
        and np.allclose(mask["lon"].values, tgt_lon.values)
    )
    if same_grid:
        mask = mask.assign_coords(lat=tgt_lat.values, lon=tgt_lon.values)
    else:
        mask = mask.interp(lat=tgt_lat, lon=tgt_lon, method="nearest")

    mask = _normalize_time_to_date(mask)
    return xr.where(mask == 1, 1.0, np.nan).astype("float32")

def _build_labels_from_mask_and_O3(hw_mask: xr.DataArray,
                                   O3: xr.DataArray,
                                   o3_thr: float) -> xr.DataArray:
    hw_mask, O3 = xr.align(hw_mask, O3, join="inner")
    y = xr.where(
        hw_mask == 1,
        xr.where(np.isfinite(O3), xr.where(O3 > o3_thr, 1, 0), np.nan),
        np.nan,
    )
    return y.astype("float32")

@dataclass
class HStarParams:
    n_bins: int = 30
    min_count: int = 80
    smooth_scale: float = 0.5

def _stack_table(dsX: xr.Dataset, y_da: xr.DataArray):
    dsX = dsX.sortby("time")
    y_da = y_da.sortby("time")
    dsX, y_da = xr.align(dsX, y_da, join="inner")
    feats = list(dsX.data_vars)
    lat_vals = np.asarray(dsX["lat"].values, dtype=np.float32)
    lon_vals = np.asarray(dsX["lon"].values, dtype=np.float32)
    lat2d, lon2d = np.meshgrid(lat_vals, lon_vals, indexing="ij")
    times = dsX["time"].values
    counts = np.zeros(len(times), dtype=np.int64)
    for it in range(len(times)):
        day_y = np.asarray(y_da.isel(time=it).values)
        keep = np.isfinite(day_y)
        for key in feats:
            if not np.any(keep):
                break
            keep &= np.isfinite(np.asarray(dsX[key].isel(time=it).values))
        counts[it] = int(keep.sum())
    n_total = int(counts.sum())
    if n_total == 0:
        return (pd.DataFrame(columns=feats), pd.Series(dtype=np.uint8, name="y"),
                pd.DataFrame(columns=["time", "lat", "lon"]))
    X_arr = np.empty((n_total, len(feats)), dtype=np.float32)
    y_arr = np.empty(n_total, dtype=np.uint8)
    time_arr = np.empty(n_total, dtype="datetime64[ns]")
    lat_arr = np.empty(n_total, dtype=np.float32)
    lon_arr = np.empty(n_total, dtype=np.float32)
    offset = 0
    for it, t in enumerate(times):
        if counts[it] == 0:
            continue
        day_y = np.asarray(y_da.isel(time=it).values)
        day_feats = {key: np.asarray(dsX[key].isel(time=it).values) for key in feats}
        keep = np.isfinite(day_y)
        for key in feats:
            keep &= np.isfinite(day_feats[key])
        iy, ix = np.where(keep)
        n = len(iy)
        if n == 0:
            continue
        sl = slice(offset, offset + n)
        for j, key in enumerate(feats):
            X_arr[sl, j] = day_feats[key][iy, ix].astype(np.float32, copy=False)
        y_arr[sl] = day_y[iy, ix].astype(np.uint8, copy=False)
        time_arr[sl] = np.datetime64(pd.Timestamp(t).to_datetime64(), "ns")
        lat_arr[sl] = lat2d[iy, ix]
        lon_arr[sl] = lon2d[iy, ix]
        offset += n
    if offset != n_total:
        X_arr, y_arr = X_arr[:offset], y_arr[:offset]
        time_arr, lat_arr, lon_arr = time_arr[:offset], lat_arr[:offset], lon_arr[:offset]
    X = pd.DataFrame(X_arr, columns=feats, copy=False)
    y = pd.Series(y_arr, name="y", copy=False)
    meta = pd.DataFrame({"time": pd.to_datetime(time_arr), "lat": lat_arr, "lon": lon_arr})
    return X, y, meta

def _time_split_8_1_1(X, y, meta, split_tuple):
    a, b, c = split_tuple
    if not np.isclose(a + b + c, 1.0) or min(a, b, c) <= 0:
        raise ValueError(f"SPLIT must contain positive fractions summing to 1.0, got {split_tuple}")
    order = np.argsort(pd.to_datetime(meta["time"]).values, kind="stable")
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    meta = meta.iloc[order].reset_index(drop=True)
    dates = pd.to_datetime(meta["time"]).dt.normalize().to_numpy()
    unique_days = np.unique(dates)
    n_days = len(unique_days)
    if n_days < 10:
        raise RuntimeError(f"Only {n_days} unique sample dates; insufficient for chronological split.")
    cut1 = min(max(int(np.floor(a * n_days)), 1), n_days - 2)
    cut2 = min(max(int(np.floor((a + b) * n_days)), cut1 + 1), n_days - 1)
    train_end, valid_end = unique_days[cut1], unique_days[cut2]
    i1 = int(np.searchsorted(dates, train_end, side="left"))
    i2 = int(np.searchsorted(dates, valid_end, side="left"))
    return (X.iloc[:i1], y.iloc[:i1], meta.iloc[:i1],
            X.iloc[i1:i2], y.iloc[i1:i2], meta.iloc[i1:i2],
            X.iloc[i2:], y.iloc[i2:], meta.iloc[i2:])

def _print_split_summary(event_name, splits):
    print(f"\n[{event_name}] chronological data partition")
    for label, y_part, meta_part in splits:
        dates = pd.to_datetime(meta_part["time"])
        if len(dates):
            start, end = dates.min().date(), dates.max().date()
        else:
            start = end = "NA"
        n = len(y_part)
        n_pos = int(np.asarray(y_part, dtype=int).sum())
        n_neg = n - n_pos
        print(f"  {label}: {start} to {end}; n={n:,}; exceedances={n_pos:,}; non-exceedances={n_neg:,}; prevalence={n_pos / n:.4f}" if n else f"  {label}: empty")

def _sample_training_rows(X, y, meta, neg_per_pos, neg_cap_per_day,
                          neg_if_no_pos_per_day, seed):
    """Downsample negative training samples by day and apply inverse-probability weights."""
    rng = np.random.default_rng(seed)
    yv = np.asarray(y, dtype=int)
    dates = pd.to_datetime(meta["time"]).dt.normalize().to_numpy()
    keep_indices, weights = [], []

    for day in pd.unique(dates):
        idx = np.flatnonzero(dates == day)
        pos_idx = idx[yv[idx] == 1]
        neg_idx = idx[yv[idx] == 0]

        keep_indices.extend(pos_idx.tolist())
        weights.extend([1.0] * len(pos_idx))
        if len(neg_idx) == 0:
            continue

        if len(pos_idx) > 0:
            want = min(int(neg_per_pos * len(pos_idx)), len(neg_idx))
        else:
            want = min(int(neg_if_no_pos_per_day), len(neg_idx))
        if neg_cap_per_day is not None:
            want = min(want, int(neg_cap_per_day))
        if want <= 0:
            continue

        chosen = rng.choice(neg_idx, size=want, replace=False)
        keep_indices.extend(chosen.tolist())
        weights.extend([len(neg_idx) / float(want)] * len(chosen))

    if not keep_indices:
        raise RuntimeError("Training sampling returned zero rows; check HW masks and O3 threshold.")

    keep_indices = np.asarray(keep_indices, dtype=int)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(keep_indices, kind="stable")
    keep_indices, weights = keep_indices[order], weights[order]

    return (
        X.iloc[keep_indices].reset_index(drop=True),
        pd.Series(yv[keep_indices], name="y"),
        meta.iloc[keep_indices].reset_index(drop=True),
        weights,
    )

def _fit_xgb(Xtr, ytr, wtr, Xva, yva, seed,param_overrides=None):
    """Fit the configured XGBoost binary classifier."""
    dtrain = xgb.DMatrix(Xtr, label=np.asarray(ytr, dtype=int), weight=wtr)
    dvalid = xgb.DMatrix(Xva, label=np.asarray(yva, dtype=int))
    params = dict(CFG["XGB_PARAMS"])
    params["seed"] = int(seed)
    if param_overrides:
        params.update(param_overrides)
    callbacks = []
    if len(np.unique(np.asarray(yva, dtype=int))) == 2:
        callbacks = [xgb.callback.EarlyStopping(
            rounds=CFG["EARLY_STOPPING_ROUNDS"],
            save_best=True,
            maximize=True,
            data_name="validation",
            metric_name="auc",
        )]

    return xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=CFG["NUM_BOOST_ROUND"],
        evals=[(dtrain, "train"), (dvalid, "validation")],
        callbacks=callbacks,
        verbose_eval=False,
    )

def _predict_xgb_in_chunks(model, X, features, chunk_size=200000):
    """Predict on the complete, unresampled test set without a large DMatrix."""
    n = len(X)
    pred = np.empty(n, dtype=np.float32)

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        dtest = xgb.DMatrix(X.iloc[start:stop][features])
        pred[start:stop] = model.predict(dtest)
        del dtest

    return pred

def _evaluate_xgb_test_set(model, Xtest, ytest, features, event_name):
    """
    Evaluate the fitted XGBoost model on the original, unweighted test set.

    ROC-AUC, trapezoidal PR-AUC and Brier score are calculated from all
    valid test samples. Curves and calibration points are retained for plotting.
    """
    y_true = np.asarray(ytest, dtype=int)
    y_prob = _predict_xgb_in_chunks(model, Xtest, features)

    valid = np.isfinite(y_prob) & np.isfinite(y_true)
    y_true = y_true[valid]
    y_prob = np.clip(y_prob[valid], 0.0, 1.0)

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            f"{event_name}: the test set must contain both classes "
            "to calculate ROC-AUC and PR-AUC."
        )

    prevalence = float(np.mean(y_true))

    roc_auc = float(roc_auc_score(y_true, y_prob))
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = float(auc(recall, precision))

    brier = float(brier_score_loss(y_true, y_prob))

    frac_positive, mean_predicted = calibration_curve(
        y_true,
        y_prob,
        n_bins=10,
        strategy="quantile"
    )

    result = {
        "category": event_name,
        "n_test": int(len(y_true)),
        "prevalence": prevalence,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Brier_score": brier,
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": recall,
        "mean_predicted_probability": mean_predicted,
        "observed_fraction_positive": frac_positive,
    }

    return result

def _get_shap_values(model, Xref):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(Xref, check_additivity=False)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        if values.shape[0] == 2:
            values = values[1]
        elif values.shape[-1] == 2:
            values = values[:, :, 1]
        else:
            raise ValueError(f"Unexpected three-dimensional SHAP array: {values.shape}")
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")
    return values

def _bin_mean_by(H, sh, n_bins=30, min_count=80):
    H = np.asarray(H, dtype=float)
    sh = np.asarray(sh, dtype=float)
    valid = np.isfinite(H) & np.isfinite(sh)
    H, sh = H[valid], sh[valid]
    if H.size < max(min_count * 3, 30):
        return np.array([]), np.array([])

    edges = np.unique(np.nanpercentile(H, np.linspace(1, 99, n_bins + 1)))
    if edges.size < 7:
        return np.array([]), np.array([])

    bx, by = [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if i == len(edges) - 2:
            m = (H >= lo) & (H <= hi)
        else:
            m = (H >= lo) & (H < hi)
        if int(m.sum()) >= min_count:
            bx.append(float(np.nanmean(H[m])))
            by.append(float(np.nanmean(sh[m])))

    if not bx:
        return np.array([]), np.array([])
    order = np.argsort(bx)
    return np.asarray(bx)[order], np.asarray(by)[order]

def _fit_spline(x, y, smooth_scale=0.5):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 6:
        return None, None
    unique_x, inverse = np.unique(x, return_inverse=True)
    if unique_x.size != x.size:
        sums = np.bincount(inverse, weights=y)
        counts = np.bincount(inverse)
        x, y = unique_x, sums / counts
    if x.size < 6:
        return None, None
    smoothing = smooth_scale * np.var(y) * len(y)
    spline = UnivariateSpline(x, y, s=smoothing)
    xs = np.linspace(x.min(), x.max(), 400)
    return xs, spline(xs)

def _hstar_from_curve(xs, ys):
    """Return the first strict sign change using linear interpolation between adjacent points."""
    if xs is None or ys is None:
        return np.nan
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    valid = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[valid], ys[valid]
    if len(xs) < 2:
        return np.nan

    cross = np.where(
        ((ys[:-1] < 0) & (ys[1:] > 0))
        | ((ys[:-1] > 0) & (ys[1:] < 0))
    )[0]
    if len(cross) == 0:
        return np.nan

    i = int(cross[0])
    y0, y1 = ys[i], ys[i + 1]
    if np.isclose(y1, y0):
        return float(xs[i])
    return float(xs[i] - y0 * (xs[i + 1] - xs[i]) / (y1 - y0))

def compute_hstar_for_feature(shap_values: np.ndarray,
                              X: pd.DataFrame,
                              feat_key: str,
                              params: Optional[HStarParams] = None) -> Dict[str, np.ndarray]:
    """Calculate the SHAP response curve and its first zero crossing; q is in g kg-1."""
    if params is None:
        params = HStarParams()
    if feat_key not in X.columns:
        raise KeyError(f"Feature {feat_key!r} not found in X columns {list(X.columns)}")

    fi = list(X.columns).index(feat_key)
    H = X[feat_key].to_numpy(dtype=float)
    sh = np.asarray(shap_values[:, fi], dtype=float)
    bx, by = _bin_mean_by(H, sh, n_bins=params.n_bins, min_count=params.min_count)
    xs, ys = _fit_spline(bx, by, smooth_scale=params.smooth_scale)
    hstar = _hstar_from_curve(xs, ys)

    return {
        "H": H, "sh": sh, "bx": bx, "by": by,
        "xs": xs, "ys": ys, "hstar": hstar,
    }

def _all_hstar_crossings(xs, ys):
    """Return all zero crossings of the smoothed SHAP response curve."""
    if xs is None or ys is None:
        return []

    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    valid = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[valid], ys[valid]

    if len(xs) < 2:
        return []

    ids = np.where(
        ((ys[:-1] < 0) & (ys[1:] > 0)) |
        ((ys[:-1] > 0) & (ys[1:] < 0))
    )[0]

    crossings = []
    for i in ids:
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]

        if not np.isclose(y1, y0):
            crossings.append(
                float(x0 - y0 * (x1 - x0) / (y1 - y0))
            )

    return crossings

def plot_q_support_at_hstar_crossings(
        results,
        windows=(0.25, 0.5, 1.0),
        bins=45):
    """
    Examine q-sample support around every SHAP zero crossing.

    q values are in g kg-1.
    Statistics use the same reference samples as the SHAP curves.
    """

    event_order = ["Hot-dry", "Warm-humid", "Hot-humid"]
    events = [e for e in event_order if e in results]

    if not events:
        raise RuntimeError("No H* results available.")

    fig, axes = plt.subplots(
        1, len(events),
        figsize=(5.0 * len(events), 4.5),
        dpi=300,
        squeeze=False
    )
    axes = axes.ravel()

    records = []

    line_colors = ["C0", "C3", "C2", "C4"]
    line_styles = ["-", "--", ":", "-."]

    for ax, event_name in zip(axes, events):

        hres = results[event_name]

        H = np.asarray(hres["H"], dtype=float)
        H = H[np.isfinite(H)]

        if H.size == 0:
            ax.set_title(event_name)
            ax.text(
                0.5, 0.5, "No valid q samples",
                transform=ax.transAxes,
                ha="center", va="center"
            )
            continue

        crossings = _all_hstar_crossings(
            hres["xs"], hres["ys"]
        )

        q_lo, q_hi = np.nanpercentile(H, [0.5, 99.5])

        if q_hi <= q_lo:
            q_lo = float(np.min(H)) - 0.5
            q_hi = float(np.max(H)) + 0.5

        ax.hist(
            H,
            bins=bins,
            range=(q_lo, q_hi),
            color="0.82",
            edgecolor="white",
            linewidth=0.5
        )

        ax.text(
            0.97, 0.96,
            f"n = {H.size:,}",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=10
        )

        for j, c in enumerate(crossings, start=1):

            q_percentile = 100.0 * np.mean(H <= c)

            n_above = int(np.sum(H > c))
            pct_above = 100.0 * n_above / H.size

            row = {
                "event": event_name,
                "crossing": f"H{j}*",
                "q_crossing_gkg": float(c),
                "q_percentile": q_percentile,
                "n_reference": int(H.size),
                "n_above": n_above,
                "pct_above": pct_above,
            }

            for w in windows:

                n_local = int(np.sum(
                    (H >= c - w) &
                    (H <= c + w)
                ))

                suffix = f"{w:g}".replace(".", "p")

                row[f"n_within_pm_{suffix}"] = n_local

                row[f"pct_within_pm_{suffix}"] = (
                    100.0 * n_local / H.size
                )

            records.append(row)

            color = line_colors[(j - 1) % len(line_colors)]
            linestyle = line_styles[
                (j - 1) % len(line_styles)
            ]

            ax.axvline(
                c,
                color=color,
                linestyle=linestyle,
                linewidth=2.0,
                label=(
                    f"H{j}*: {c:.1f} "
                    f"(P{q_percentile:.1f})"
                ),
                zorder=3
            )

        if not crossings:
            ax.text(
                0.5, 0.8,
                "No zero crossing",
                transform=ax.transAxes,
                ha="center"
            )

        x_values = [q_lo, q_hi] + crossings
        span = max(x_values) - min(x_values)
        margin = max(0.02 * span, 0.05)

        ax.set_xlim(
            min(x_values) - margin,
            max(x_values) + margin
        )

        ax.set_title(event_name, fontsize=13)
        ax.set_xlabel(r"$q$ (g kg$^{-1}$)", fontsize=12)

        ax.grid(
            axis="y",
            linestyle="--",
            linewidth=0.7,
            alpha=0.3
        )

        ax.tick_params(labelsize=10)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if crossings:
            ax.legend(
                frameon=False,
                fontsize=9,
                loc="best"
            )

    axes[0].set_ylabel(
        "Number of reference samples",
        fontsize=12
    )

    fig.suptitle(
        r"q sample distribution and SHAP zero crossings",
        fontsize=14,
        y=1.02
    )

    fig.text(
        0.5, 0.005,
        "Histograms show the 0.5th–99.5th percentile range; "
        "statistics use all finite reference samples.",
        ha="center",
        fontsize=9,
        color="0.3"
    )

    fig.tight_layout(rect=[0, 0.04, 1, 0.96])

    df = pd.DataFrame(records)

    return fig, df

def _run_hstar_block_bootstrap(
        event_name, hres, meta_ref, params_h):

    """
    7-day temporal block bootstrap.

    Keep the fitted XGBoost model fixed and summarize the zero crossings from each resample:
    1. First zero crossing
    2. Second zero crossing
    3. Number of zero crossings
    """

    H = np.asarray(hres["H"], dtype=float)
    sh = np.asarray(hres["sh"], dtype=float)

    dates = pd.to_datetime(
        meta_ref["time"]
    ).dt.normalize()

    if len(dates) != len(H):
        raise ValueError(
            "meta_ref and SHAP sample lengths do not match."
        )

    block_days = CFG["BOOTSTRAP_BLOCK_DAYS"]
    years = dates.dt.year.to_numpy()
    day_of_summer = (dates - pd.to_datetime(dates.dt.year.astype(str) + "-06-01")).dt.days.to_numpy()
    groups_by_year = {}
    for year in np.unique(years):
        year_idx = np.flatnonzero(years == year)
        block_ids = day_of_summer[year_idx] // block_days
        year_groups = [year_idx[block_ids == block_id] for block_id in np.unique(block_ids)]
        year_groups = [group for group in year_groups if len(group)]
        if year_groups:
            groups_by_year[int(year)] = year_groups
    if not groups_by_year or any(len(groups) < 2 for groups in groups_by_year.values()):
        counts = {year: len(groups) for year, groups in groups_by_year.items()}
        raise RuntimeError(f"{event_name}: insufficient 7-day blocks within one or more summers: {counts}")
    n_blocks = sum(len(groups) for groups in groups_by_year.values())
    blocks_by_year = {year: len(groups) for year, groups in groups_by_year.items()}
    rng = np.random.default_rng(
        CFG["RNG_SEED"] + 9100
    )

    nrep = CFG["BOOTSTRAP_REPS"]

    first_crossings = np.full(nrep, np.nan)
    second_crossings = np.full(nrep, np.nan)

    crossing_counts = np.zeros(nrep, dtype=int)

    for b in range(nrep):
        sampled_groups = []
        for year, year_groups in groups_by_year.items():
            selected = rng.integers(0, len(year_groups), size=len(year_groups))
            sampled_groups.extend(year_groups[i] for i in selected)
        idx = np.concatenate(sampled_groups)

        Xb = pd.DataFrame({
            "q": H[idx]
        })

        SHAPb = sh[idx].reshape(-1, 1)

        rb = compute_hstar_for_feature(
            SHAPb,
            Xb,
            "q",
            params_h
        )

        crossings = _all_hstar_crossings(
            rb["xs"], rb["ys"]
        )

        crossing_counts[b] = len(crossings)

        if len(crossings) >= 1:
            first_crossings[b] = crossings[0]

        if len(crossings) >= 2:
            second_crossings[b] = crossings[1]

    valid_first = np.isfinite(first_crossings)
    first_vals = first_crossings[valid_first]

    valid_second = np.isfinite(second_crossings)
    second_vals = second_crossings[valid_second]

    p_zero = np.mean(crossing_counts == 0)
    p_one = np.mean(crossing_counts == 1)
    p_two = np.mean(crossing_counts == 2)
    p_three_plus = np.mean(crossing_counts >= 3)

    summary = {

        "category": event_name,

        "n_blocks": n_blocks,
        "blocks_by_summer": blocks_by_year,
        "n_bootstrap": nrep,

        "first_n_valid": len(first_vals),
        "first_valid_fraction": valid_first.mean(),

        "first_median": (
            np.median(first_vals)
            if len(first_vals) else np.nan
        ),

        "first_SD": (
            np.std(first_vals, ddof=1)
            if len(first_vals) > 1 else np.nan
        ),

        "first_CI95_lower": (
            np.percentile(first_vals, 2.5)
            if len(first_vals) else np.nan
        ),

        "first_CI95_upper": (
            np.percentile(first_vals, 97.5)
            if len(first_vals) else np.nan
        ),

        "second_n_valid": len(second_vals),

        "second_valid_fraction": valid_second.mean(),

        "second_median": (
            np.median(second_vals)
            if len(second_vals) else np.nan
        ),

        "second_SD": (
            np.std(second_vals, ddof=1)
            if len(second_vals) > 1 else np.nan
        ),

        "second_CI95_lower": (
            np.percentile(second_vals, 2.5)
            if len(second_vals) else np.nan
        ),

        "second_CI95_upper": (
            np.percentile(second_vals, 97.5)
            if len(second_vals) else np.nan
        ),

        "P_0_crossings": p_zero,
        "P_exactly_1": p_one,
        "P_exactly_2": p_two,
        "P_3_or_more": p_three_plus,

        "multiple_crossing_fraction": (
            np.mean(crossing_counts > 1)
        )
    }

    return summary

def _run_hstar_robustness_checks(
    event_name, hres,
    Xtr, ytr, wtr,
    Xtr0, ytr0, mtr0,
    Xva, yva,
    Xref, base_features, params_h
):
    """H* robustness tests; print results only, save no files."""

    baseline = float(hres["hstar"])

    if CFG["RUN_CURVE_SENSITIVITY"]:
        records = []

        cached_sv = np.asarray(hres["sh"]).reshape(-1, 1)
        cached_X = pd.DataFrame({"q": hres["H"]})

        for nbins in (20, 30, 40):
            for smooth in (0.25, 0.5, 1.0):
                p = HStarParams(
                    n_bins=nbins,
                    min_count=80,
                    smooth_scale=smooth
                )

                rr = compute_hstar_for_feature(
                    cached_sv, cached_X, "q", p
                )

                records.append({
                    "n_bins": nbins,
                    "smooth_scale": smooth,
                    "Hstar": rr["hstar"],
                    "delta": (
                        rr["hstar"] - baseline
                        if np.isfinite(rr["hstar"])
                        and np.isfinite(baseline)
                        else np.nan
                    ),
                    "zero_crossings": _all_hstar_crossings(
                        rr["xs"], rr["ys"]
                    )
                })

        if records:
            table = pd.DataFrame(records)
            print(f"\n[{event_name}] Curve-fitting sensitivity")
            print(table[["n_bins", "smooth_scale", "Hstar", "delta"]].to_string(index=False))

    if CFG["RUN_MODEL_CONFIG_SENSITIVITY"]:
        records = []

        for name, overrides in CFG["MODEL_CONFIG_VARIANTS"].items():
            model = None

            try:
                model = _fit_xgb(
                    Xtr[base_features], ytr, wtr,
                    Xva[base_features], yva,
                    CFG["RNG_SEED"],
                    param_overrides=overrides
                )

                sv = _get_shap_values(
                    model, Xref[base_features]
                )

                rr = compute_hstar_for_feature(
                    sv, Xref[base_features], "q", params_h
                )

                records.append({
                    "variant": name,
                    "Hstar": rr["hstar"],
                    "delta": rr["hstar"] - baseline,
                    "zero_crossings": _all_hstar_crossings(
                        rr["xs"], rr["ys"]
                    )
                })

            except Exception as exc:
                print(f"[WARN] {name}: {type(exc).__name__}: {exc}")

            finally:
                if model is not None:
                    del model
                gc.collect()

        if records:
            table = pd.DataFrame(records)
            print(f"\n[{event_name}] Model-configuration sensitivity")
            print(table[["variant", "Hstar", "delta"]].to_string(index=False))

    if CFG["RUN_FEATURE_GROUP_SENSITIVITY"]:
        records = []

        for name, drop_features in CFG["FEATURE_GROUP_VARIANTS"].items():
            model = None

            try:
                feats = [
                    f for f in base_features
                    if f not in set(drop_features)
                ]

                model = _fit_xgb(
                    Xtr[feats], ytr, wtr,
                    Xva[feats], yva,
                    CFG["RNG_SEED"]
                )

                sv = _get_shap_values(model, Xref[feats])

                rr = compute_hstar_for_feature(
                    sv, Xref[feats], "q", params_h
                )

                records.append({
                    "variant": name,
                    "n_features": len(feats),
                    "Hstar": rr["hstar"],
                    "delta": rr["hstar"] - baseline,
                    "zero_crossings": _all_hstar_crossings(
                        rr["xs"], rr["ys"]
                    )
                })

            except Exception as exc:
                print(f"[WARN] {name}: {type(exc).__name__}: {exc}")

            finally:
                if model is not None:
                    del model
                gc.collect()

        if records:
            table = pd.DataFrame(records)
            print(f"\n[{event_name}] Feature-group sensitivity")
            print(table[["variant", "n_features", "Hstar", "delta"]].to_string(index=False))

    if CFG["RUN_SAMPLING_SENSITIVITY"]:
        cases = []

        for ratio in CFG["SENSITIVITY_NEG_RATIOS"]:
            cases.append((
                f"negative_ratio_{ratio}",
                ratio, CFG["RNG_SEED"],
                CFG["NEG_IF_NO_POS_PER_DAY"]
            ))

        for seed in CFG["SENSITIVITY_SEEDS"]:
            cases.append((
                f"sampling_seed_{seed}",
                CFG["NEG_PER_POS"], seed,
                CFG["NEG_IF_NO_POS_PER_DAY"]
            ))

        cases.append((
            "no_positive_day_negatives_0",
            CFG["NEG_PER_POS"], CFG["RNG_SEED"], 0
        ))

        records = []

        for name, ratio, sample_seed, no_pos_cap in cases:
            model = None

            try:
                Xs, ys, ms, ws = _sample_training_rows(
                    Xtr0, ytr0, mtr0,
                    ratio,
                    CFG["NEG_CAP_PER_DAY"],
                    no_pos_cap,
                    sample_seed
                )

                model = _fit_xgb(
                    Xs[base_features], ys, ws,
                    Xva[base_features], yva,
                    CFG["RNG_SEED"]
                )

                sv = _get_shap_values(
                    model, Xref[base_features]
                )

                rr = compute_hstar_for_feature(
                    sv, Xref[base_features], "q", params_h
                )

                records.append({
                    "variant": name,
                    "Hstar": rr["hstar"],
                    "delta": rr["hstar"] - baseline,
                    "zero_crossings": _all_hstar_crossings(
                        rr["xs"], rr["ys"]
                    )
                })

                del Xs, ys, ms, ws, sv, rr

            except Exception as exc:
                print(f"[WARN] {name}: {type(exc).__name__}: {exc}")

            finally:
                if model is not None:
                    del model
                gc.collect()

        if records:
            table = pd.DataFrame(records)
            print(f"\n[{event_name}] Training-sampling sensitivity")
            print(table[["variant", "Hstar", "delta"]].to_string(index=False))

def run_one_event(event_name: str, mask_file: str, common_vars: Dict[str, object]) -> Dict:
    print(f"\n===== H* BASELINE MODEL: {event_name} =====")
    hw = _open_var(mask_file, CFG["hw_mask_var"], CFG["dim_map"])
    hw_mask = _align_mask_to_target_grid(hw, common_vars["lat_tgt"], common_vars["lon_tgt"])
    y_da = _build_labels_from_mask_and_O3(hw_mask, common_vars["O3"], CFG["O3_THR"])
    X, y, meta = _stack_table(common_vars["predictors"], y_da)
    n_all = len(y)
    n_pos = int((y == 1).sum())
    n_neg = n_all - n_pos
    prevalence = n_pos / n_all if n_all else np.nan
    print(f"[{event_name}] complete-case samples={n_all:,}; O3 exceedances={n_pos:,}; non-exceedances={n_neg:,}; prevalence={prevalence:.4f}")
    if n_all == 0 or len(np.unique(y)) < 2:
        raise RuntimeError(f"{event_name}: no usable samples or only one target class.")
    features = CFG["BASE_FEATURES"]
    Xtr0, ytr0, mtr0, Xva, yva, mva, Xte, yte, mte = _time_split_8_1_1(X, y, meta, CFG["SPLIT"])
    _print_split_summary(event_name, [
        ("Training (before negative downsampling)", ytr0, mtr0),
        ("Validation", yva, mva),
        ("Independent test", yte, mte)
    ])
    del X, y, meta, y_da, hw, hw_mask
    gc.collect()
    Xtr, ytr, mtr, wtr = _sample_training_rows(
        Xtr0, ytr0, mtr0, CFG["NEG_PER_POS"], CFG["NEG_CAP_PER_DAY"],
        CFG["NEG_IF_NO_POS_PER_DAY"], CFG["RNG_SEED"])
    if np.unique(ytr).size != 2:
        raise RuntimeError(f"{event_name}: the training period contains only one target class.")
    n_train_pos = int(np.asarray(ytr, dtype=int).sum())
    n_train_neg = len(ytr) - n_train_pos
    print(f"[{event_name}] sampled training rows={len(ytr):,}; positives={n_train_pos:,}; negatives={n_train_neg:,}; validation={len(yva):,}; test={len(yte):,}")
    missing = [name for name in features if name not in Xtr.columns]
    if missing:
        raise KeyError(f"Missing predictors for {event_name}: {missing}")
    model = _fit_xgb(Xtr[features], ytr, wtr, Xva[features], yva, CFG["RNG_SEED"])
    XGB_EVAL_RESULTS[event_name] = _evaluate_xgb_test_set(model, Xte, yte, features, event_name)
    if CFG["SAVE_MODELS"]:
        model_dir = Path(CFG["OUT_DIR"]) / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(model_dir / f"{event_name.lower().replace('-', '_')}.json")
    rng = np.random.default_rng(CFG["RNG_SEED"])
    if len(Xte) > CFG["PLOT_SUBSAMPLE"]:
        ref_idx = np.sort(rng.choice(len(Xte), size=CFG["PLOT_SUBSAMPLE"], replace=False))
        Xref = Xte.iloc[ref_idx].reset_index(drop=True)
        meta_ref = mte.iloc[ref_idx].reset_index(drop=True)
    else:
        Xref = Xte.reset_index(drop=True)
        meta_ref = mte.reset_index(drop=True)
    shap_values = _get_shap_values(model, Xref[features])
    params_h = HStarParams(n_bins=CFG["HSTAR_N_BINS"], min_count=CFG["HSTAR_MIN_COUNT"], smooth_scale=CFG["HSTAR_SMOOTH_SCALE"])
    hres = compute_hstar_for_feature(shap_values, Xref[features], "q", params_h)
    print(f"[{event_name}] H* = {hres['hstar']:.1f} g kg-1; reference n={len(Xref):,}")
    _run_hstar_robustness_checks(
        event_name=event_name, hres=hres, Xtr=Xtr, ytr=ytr, wtr=wtr,
        Xtr0=Xtr0, ytr0=ytr0, mtr0=mtr0, Xva=Xva, yva=yva,
        Xref=Xref, base_features=features, params_h=params_h)
    if CFG["RUN_BLOCK_BOOTSTRAP"]:
        BOOTSTRAP_RESULTS[event_name] = _run_hstar_block_bootstrap(
            event_name=event_name, hres=hres, meta_ref=meta_ref, params_h=params_h)
    del model, Xtr0, ytr0, mtr0, Xtr, ytr, mtr, wtr, Xva, yva, mva
    del Xte, yte, mte, Xref, shap_values, meta_ref
    gc.collect()
    return hres

def _convert_q_units(da, target):
    units = str(da.attrs.get("units", "")).lower().replace(" ", "").replace("_", "")
    kg_units = {"kg/kg", "kgkg-1", "kgkg^-1", "kgkg**-1", "kgkg−1", "kgkg−¹"}
    g_units = {"g/kg", "gkg-1", "gkg^-1", "gkg**-1", "gkg−1", "gkg−¹"}
    if units in kg_units:
        factor = 1.0 if target == "kgkg" else 1000.0
    elif units in g_units:
        factor = 0.001 if target == "kgkg" else 1.0
    else:
        raise ValueError(f"Unsupported specific-humidity units: {da.attrs.get('units', 'missing')}")
    out = da * factor
    out.attrs.update(da.attrs)
    out.attrs["units"] = "kg kg-1" if target == "kgkg" else "g kg-1"
    return out

def _align_nearest(da, lat, lon):
    return da.sel(lat=lat, lon=lon, method="nearest").assign_coords(lat=lat, lon=lon)

def _align_linear(da, lat, lon):
    da = _ensure_lat_asc(da)
    return da.interp(lat=lat, lon=lon, method="linear").assign_coords(lat=lat, lon=lon)

def _safe_pd_with_ci(gam, term_id, grid, width=0.95):
    x = np.asarray(grid[:, term_id]).ravel()
    try:
        result = gam.partial_dependence(term=term_id, X=grid, width=width)
    except TypeError:
        result = gam.partial_dependence(term=term_id, X=grid)
    if isinstance(result, (tuple, list)) and len(result) == 2:
        effect = np.asarray(result[0]).ravel()
        ci = np.asarray(result[1])
        if ci.ndim == 2 and ci.shape[1] == 2:
            lower, upper = ci[:, 0].ravel(), ci[:, 1].ravel()
        elif ci.ndim == 2 and ci.shape[0] == 2:
            lower, upper = ci[0].ravel(), ci[1].ravel()
        else:
            lower = upper = None
    else:
        effect = np.asarray(result).ravel()
        lower = upper = None
    n = min(x.size, effect.size)
    if lower is not None and upper is not None:
        lower, upper = lower[:n], upper[:n]
        if lower.size != n or upper.size != n:
            lower = upper = None
    return x[:n], effect[:n], lower, upper

def _format_pvalue(p):
    if not np.isfinite(p):
        return r"$p$ = NA"
    return r"$p$ < 0.001" if p < 0.001 else rf"$p$ = {p:.3f}"

def _gam_lambda_vector(gam):
    values = []
    for term in gam.terms:
        if getattr(term, "isintercept", False):
            continue
        values.extend(np.asarray(term.lam, dtype=float).ravel().tolist())
    return np.asarray(values, dtype=float)

def run_gam_analysis():
    try:
        from pygam import LinearGAM, s, te
    except ImportError as exc:
        raise ImportError("pygam is required for the GAM analysis. Install requirements.txt first.") from exc
    masks = {}
    for key, path in CFG["gam_mask_files"].items():
        masks[key] = _open_var(path, CFG["gam_mask_var"], CFG["dim_map"])
    lat, lon = masks["WH"]["lat"], masks["WH"]["lon"]
    for key in ("HD", "HH"):
        masks[key] = _align_nearest(masks[key], lat, lon)
    o3 = _align_nearest(_open_var(CFG["o3_nc"], CFG["o3_var"], CFG["dim_map"]), lat, lon)
    q = _convert_q_units(_align_nearest(_open_var(CFG["q_sfc_nc"], CFG["varnames"]["q"], CFG["dim_map"]), lat, lon), "kgkg")
    tmax = _maybe_kelvin_to_c(_align_nearest(_open_var(CFG["t2m_nc"], CFG["varnames"]["t2m"], CFG["dim_map"]), lat, lon))
    ssr = _align_nearest(_open_var(CFG["ssr_nc"], CFG["varnames"]["ssr"], CFG["dim_map"]), lat, lon)
    u10 = _align_nearest(_open_var(CFG["u10_nc"], CFG["varnames"]["u10"], CFG["dim_map"]), lat, lon)
    v10 = _align_nearest(_open_var(CFG["v10_nc"], CFG["varnames"]["v10"], CFG["dim_map"]), lat, lon)
    blh = _align_linear(_open_var(CFG["blh_nc"], CFG["varnames"]["blh"], CFG["dim_map"]), lat, lon)
    aligned = xr.align(o3, q, tmax, ssr, u10, v10, blh, *masks.values(), join="inner")
    o3, q, tmax, ssr, u10, v10, blh = aligned[:7]
    masks = {key: aligned[7 + i] for i, key in enumerate(masks)}
    hw_union = (masks["HD"] > CFG["GAM_MASK_THRESHOLD"]) | (masks["WH"] > CFG["GAM_MASK_THRESHOLD"]) | (masks["HH"] > CFG["GAM_MASK_THRESHOLD"])
    doy = xr.DataArray(o3.time.dt.dayofyear.values, coords={"time": o3.time}, dims=("time",))
    doy3 = xr.broadcast(o3, doy)[1]
    ventilation = np.hypot(u10, v10) * blh
    mask = hw_union.values if CFG["GAM_FIT_MODE"] == "HW" else np.isfinite(o3.values)
    arrays = [np.asarray(var.values[mask]).ravel() for var in (o3, q, tmax, ssr, ventilation, doy3)]
    y, x_q, x_t, x_s, x_v, x_d = arrays
    valid = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    y, x_q, x_t, x_s, x_v, x_d = [a[valid] for a in arrays]
    if y.size == 0:
        raise RuntimeError("No valid samples remain for the GAM analysis.")
    rng = np.random.default_rng(CFG["GAM_RANDOM_SEED"])
    if y.size > CFG["GAM_MAX_SAMPLES"]:
        idx = rng.choice(y.size, size=CFG["GAM_MAX_SAMPLES"], replace=False)
        y, x_q, x_t, x_s, x_v, x_d = [a[idx] for a in (y, x_q, x_t, x_s, x_v, x_d)]
    lo, hi = CFG["GAM_CLIP_PERCENTILES"]
    y, x_q, x_t, x_s, x_v = [np.clip(a, *np.nanpercentile(a, [lo, hi])) for a in (y, x_q, x_t, x_s, x_v)]
    X = np.column_stack([x_q, x_t, x_s, x_d, x_v])
    gam_template = LinearGAM(
        s(0, n_splines=6) + s(1, n_splines=15) +
        s(2, n_splines=10) + s(3, n_splines=4) + s(4, n_splines=10) +
        te(0, 1, n_splines=[8, 8])
    )
    n_penalties = sum(
        np.asarray(term.lam, dtype=float).size
        for term in gam_template.terms
        if not getattr(term, "isintercept", False)
    )
    shared_lams = np.repeat(CFG["GAM_LAM_GRID"][:, None], n_penalties, axis=1)
    rng_lam = np.random.default_rng(CFG["GAM_LAM_RANDOM_SEED"])
    independent_lams = 10.0 ** rng_lam.uniform(
        np.log10(CFG["GAM_LAM_MIN"]),
        np.log10(CFG["GAM_LAM_MAX"]),
        size=(CFG["GAM_LAM_RANDOM_CANDIDATES"], n_penalties)
    )
    candidate_lams = np.vstack([shared_lams, independent_lams])
    model_scores = gam_template.gridsearch(
        X, y, lam=candidate_lams, objective="GCV",
        progress=False, return_scores=True, keep_best=False
    )
    scored_models = [(model, float(score), _gam_lambda_vector(model))
                     for model, score in model_scores.items()]
    shared_models = [item for item in scored_models
                     if item[2].size == n_penalties and np.allclose(item[2], item[2][0])]
    independent_models = [item for item in scored_models
                          if item[2].size == n_penalties and not np.allclose(item[2], item[2][0])]
    if not shared_models or not independent_models:
        raise RuntimeError("GAM GCV search did not return both shared- and independent-lambda fits.")
    best_shared = min(shared_models, key=lambda item: item[1])
    best_independent = min(independent_models, key=lambda item: item[1])
    if best_independent[1] < best_shared[1]:
        gam = best_independent[0]
        selected_smoothing = "independent"
    else:
        gam = best_shared[0]
        selected_smoothing = "shared"
    probe_idx = np.linspace(0, len(X) - 1, min(20000, len(X)), dtype=int)
    pred_diff = best_independent[0].predict(X[probe_idx]) - best_shared[0].predict(X[probe_idx])
    LOGGER.info(
        "GAM GCV comparison: shared=%.6g; independent=%.6g; selected=%s; "
        "prediction MAE difference=%.6g",
        best_shared[1], best_independent[1], selected_smoothing,
        float(np.mean(np.abs(pred_diff)))
    )
    LOGGER.info("Selected GAM lambda vector: %s", np.round(_gam_lambda_vector(gam), 6).tolist())
    pvals = np.asarray(gam.statistics_["p_values"])
    term_indices = [i for i, term in enumerate(gam.terms) if not getattr(term, "isintercept", False)]
    if len(term_indices) != 6 or max(term_indices) >= pvals.size:
        raise RuntimeError(f"Unexpected GAM term or p-value structure: {pvals}")
    term_p_map = {term_id: float(pvals[index]) for term_id, index in enumerate(term_indices)}
    LOGGER.info("GAM fitted using %s samples", len(y))
    return {"gam": gam, "term_p_map": term_p_map, "x_q": x_q, "x_t": x_t,
            "x_s": x_s, "x_d": x_d, "x_v": x_v}

def load_hstar_predictors():
    target_mask = _open_var(CFG["hw_mask_files"]["Hot-dry"], CFG["hw_mask_var"], CFG["dim_map"])
    lat, lon = target_mask["lat"], target_mask["lon"]
    o3 = _interp_to_target_grid(_open_var(CFG["o3_nc"], CFG["o3_var"], CFG["dim_map"]), lat, lon)
    t2m = _maybe_kelvin_to_c(_interp_to_target_grid(_open_var(CFG["t2m_nc"], CFG["varnames"]["t2m"], CFG["dim_map"]), lat, lon))
    tw = _interp_to_target_grid(_open_var(CFG["tw_nc"], CFG["varnames"]["tw"], CFG["dim_map"]), lat, lon)
    q = _convert_q_units(_interp_to_target_grid(_open_var(CFG["q_sfc_nc"], CFG["varnames"]["q"], CFG["dim_map"]), lat, lon), "gkg")
    predictors = {"t2m": t2m.astype("float32"), "tw": tw.astype("float32"), "q": q.astype("float32")}
    sources = [
        ("blh", CFG["blh_nc"], "blh"), ("ssr", CFG["ssr_nc"], "ssr"),
        ("tcc", CFG["tcc_nc"], "tcc"), ("u10", CFG["u10_nc"], "u10"),
        ("v10", CFG["v10_nc"], "v10"), ("VPD", CFG["VPD_nc"], "VPD"),
        ("swvl1", CFG["swvl1_nc"], "swvl1"), ("sshf", CFG["sshf_nc"], "sshf"),
        ("slhf", CFG["slhf_nc"], "slhf")]
    for name, path, varname in sources:
        da = _interp_to_target_grid(_open_var(path, CFG["varnames"][varname], CFG["dim_map"]), lat, lon)
        if name == "tcc" and float(da.max().item()) > 1.5:
            da = da / 100.0
        if name in ("sshf", "slhf") and CFG["FLIP_FLUX_TO_UPWARD_POS"]:
            da = -da
        predictors[name] = da.astype("float32")
    full_time = pd.DatetimeIndex(t2m.time.values).sort_values().unique()
    o3 = o3.reindex(time=full_time)
    predictors = {key: value.reindex(time=full_time).astype("float32") for key, value in predictors.items()}
    predictor_ds = xr.Dataset(predictors)
    LOGGER.info("H* predictors loaded: %s", list(predictor_ds.data_vars))
    return {"lat_tgt": lat, "lon_tgt": lon, "O3": o3.astype("float32"), "predictors": predictor_ds}

def _add_panel_heading(ax, letter, label, fontsize=18, y=1.02):
    ax.text(0.0, y, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=fontsize, fontweight="bold", clip_on=False)
    ax.text(0.5, y, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=fontsize, clip_on=False)

def plot_hstar_panel(fig, subspec, result, panel_letter, panel_label, max_scatter=20000, random_state=42, show_ylabel=True):
    rng = np.random.default_rng(random_state)
    H, sh = result["H"], result["sh"]
    idx = np.arange(len(H))
    if len(idx) > max_scatter:
        idx = rng.choice(idx, size=max_scatter, replace=False)
    inner = subspec.subgridspec(2, 2, height_ratios=[0.35, 3.62], width_ratios=[3.8, 0.65], hspace=0.03, wspace=0.03)
    ax_top = fig.add_subplot(inner[0, 0])
    ax_main = fig.add_subplot(inner[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(inner[1, 1], sharey=ax_main)
    ax_main.scatter(H[idx], sh[idx], s=6, alpha=0.18, linewidths=0)
    ax_main.plot(result["bx"], result["by"], "o", ms=4.8, color="#1f77b4")
    if result["xs"] is not None:
        ax_main.plot(result["xs"], result["ys"], lw=2.2, color="#ff7f0e")
    hstar = result["hstar"]
    if np.isfinite(hstar):
        ax_main.axvline(hstar, color="black", lw=1.8)
        x0, x1 = ax_main.get_xlim()
        y0, y1 = ax_main.get_ylim()
        ax_main.text(x0 + 0.55 * (x1 - x0), y0 + 0.88 * (y1 - y0), f"H* = {hstar:.1f}", ha="left", va="top", fontsize=14)
    ax_main.axhline(0, color="0.45", ls="--", lw=1.2)
    ax_main.set_xlabel(r"q (g kg$^{-1}$)", fontsize=15)
    ax_main.set_ylabel("SHAP(q)" if show_ylabel else "", fontsize=15)
    ax_main.tick_params(labelsize=13)
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)
    ax_top.hist(H, bins=36, density=True, alpha=0.48, edgecolor="none")
    ax_top.axis("off")
    _add_panel_heading(ax_top, panel_letter, panel_label)
    ax_right.hist(sh, bins=36, density=True, orientation="horizontal", alpha=0.48, edgecolor="none")
    ax_right.axis("off")
    return ax_main

def plot_hstar_row(fig, subspec, results):
    for j, (event, letter) in enumerate((("Hot-dry", "g"), ("Warm-humid", "h"), ("Hot-humid", "i"))):
        plot_hstar_panel(fig, subspec[j], results[event], letter, event, show_ylabel=(j == 0))

def plot_main_figure(gam_result, hstar_results):
    gam = gam_result["gam"]
    pmap = gam_result["term_p_map"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
    fig = plt.figure(figsize=(14, 12.8), dpi=300)
    gs = fig.add_gridspec(3, 3, hspace=0.62, wspace=0.26, height_ratios=[1, 1, 1])
    letters = ["a", "b", "c", "d", "e"]
    titles = ["T", "q", "SSR", "VENT", "DOY"]
    xlabels = ["T (°C)", r"q (g kg$^{-1}$)", r"SSR (W m$^{-2}$)", r"VENT (m$^2$ s$^{-1}$)", "Day of year"]
    terms = [1, 0, 2, 4, 3]
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for i, term in enumerate(terms):
        row, col = positions[i]
        ax = fig.add_subplot(gs[row, col])
        grid = gam.generate_X_grid(term=term, n=200)
        x, effect, lower, upper = _safe_pd_with_ci(gam, term, grid)
        if term == 0:
            x = x * 1000.0
        ax.plot(x, effect, lw=2.3, color="#604A7B")
        if lower is not None and upper is not None:
            ax.fill_between(x, lower, upper, alpha=0.42, color="#D2C8DE", linewidth=0)
        ax.axhline(0, color="0.5", ls="--", lw=1.1)
        _add_panel_heading(ax, letters[i], titles[i])
        ax.set_xlabel(xlabels[i], fontsize=14)
        if col == 0:
            ax.set_ylabel("Effect on O$_3$", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.text(0.97, 0.95, _format_pvalue(pmap[term]), transform=ax.transAxes, ha="right", va="top", fontsize=11)
        if i == 0:
            ax.set_ylim(-50, 50)
        if i == 4:
            ax.set_ylim(8, 28)
    ax_te = fig.add_subplot(gs[1, 2])
    q_grid = np.linspace(np.nanpercentile(gam_result["x_q"], 1), np.nanpercentile(gam_result["x_q"], 99), 70)
    t_grid = np.linspace(np.nanpercentile(gam_result["x_t"], 1), np.nanpercentile(gam_result["x_t"], 99), 70)
    QG, TG = np.meshgrid(q_grid, t_grid)
    Xg = np.column_stack([QG.ravel(), TG.ravel(), np.full(QG.size, np.nanmedian(gam_result["x_s"])),
                          np.full(QG.size, np.nanmedian(gam_result["x_d"])), np.full(QG.size, np.nanmedian(gam_result["x_v"]))])
    Z = np.asarray(gam.partial_dependence(term=5, X=Xg)).reshape(QG.shape)
    norm = mpl.colors.TwoSlopeNorm(vmin=-90, vcenter=0, vmax=90)
    im = ax_te.pcolormesh(QG * 1000.0, TG, Z, shading="auto", cmap="RdBu_r", norm=norm)
    _add_panel_heading(ax_te, "f", "T & q")
    ax_te.set_xlabel(r"q (g kg$^{-1}$)", fontsize=14)
    ax_te.set_ylabel("T (°C)", fontsize=14)
    ax_te.tick_params(labelsize=12)
    ax_te.text(0.97, 0.95, _format_pvalue(pmap[5]), transform=ax_te.transAxes, ha="right", va="top", fontsize=11)
    cbar = fig.colorbar(im, ax=ax_te, fraction=0.046, pad=0.06)
    cbar.set_label("Effect on O$_3$", fontsize=13)
    plot_hstar_row(fig, gs[2, :].subgridspec(1, 3, wspace=0.25), hstar_results)
    fig.tight_layout()
    return fig

def plot_hstar_bootstrap_uncertainty(bootstrap_results):
    rows = []
    for event in ("Hot-dry", "Warm-humid", "Hot-humid"):
        if event not in bootstrap_results:
            continue
        res = bootstrap_results[event]
        if np.isfinite(res.get("first_median", np.nan)):
            rows.append({"category": event, "median": res["first_median"],
                         "lower": res["first_CI95_lower"], "upper": res["first_CI95_upper"],
                         "valid_fraction": res["first_valid_fraction"], "n_valid": res["first_n_valid"],
                         "n_bootstrap": res["n_bootstrap"]})
    if not rows:
        raise RuntimeError("No valid bootstrap H* estimates are available.")
    df = pd.DataFrame(rows)
    y = np.arange(len(df))[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
    for yi, row in zip(y, df.itertuples()):
        ax.errorbar(row.median, yi, xerr=[[row.median - row.lower], [row.upper - row.median]],
                    fmt="o", color="black", ecolor="#377eb8", elinewidth=1.8, capsize=4, zorder=3)
        ax.annotate(f"{row.median:.1f} [{row.lower:.1f}, {row.upper:.1f}]", xy=(row.upper, yi),
                    xytext=(7, 0), textcoords="offset points", ha="left", va="center", fontsize=9)
    ax.set_yticks(y, df["category"])
    ax.set_xlabel(r"$H^*$ (g kg$^{-1}$)")
    ax.set_title("Uncertainty in H*")
    ax.set_xlim(min(0.0, float(df["lower"].min()) - 1), float(df["upper"].max()) + 4)
    ax.grid(axis="x", ls="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig, df

def plot_xgb_test_evaluation(evaluation_results):
    order = ["Hot-dry", "Warm-humid", "Hot-humid"]
    colors = {"Hot-dry": "#d95f02", "Warm-humid": "#1b9e77", "Hot-humid": "#7570b3"}
    available = [event for event in order if event in evaluation_results]
    if not available:
        raise RuntimeError("No XGBoost test-set metrics are available.")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), dpi=300)
    ax_roc, ax_pr, ax_cal = axes
    for event in available:
        res, color = evaluation_results[event], colors[event]
        ax_roc.plot(res["fpr"], res["tpr"], color=color, lw=2, label=f"{event} (AUC={res['ROC_AUC']:.3f})")
        ax_pr.plot(res["recall"], res["precision"], color=color, lw=2, label=f"{event} (PR-AUC={res['PR_AUC']:.3f})")
        ax_cal.plot(res["mean_predicted_probability"], res["observed_fraction_positive"], marker="o", ms=4, color=color, lw=1.8, label=f"{event} (Brier={res['Brier_score']:.3f})")
    ax_roc.plot([0, 1], [0, 1], "--", color="0.55", lw=1.1)
    ax_cal.plot([0, 1], [0, 1], "--", color="0.55", lw=1.1)
    settings = [(ax_roc, "False positive rate", "True positive rate", "ROC curves", "lower right"),
                (ax_pr, "Recall", "Precision", "Precision-recall curves", "lower left"),
                (ax_cal, "Mean predicted probability", "Observed event frequency", "Calibration curves", "upper left")]
    for letter, (ax, xlabel, ylabel, heading, loc) in zip("abc", settings):
        _add_panel_heading(ax, letter, heading, fontsize=14)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02 if ax is not ax_cal else 1)
        ax.grid(alpha=0.18, ls=":")
        ax.legend(frameon=False, fontsize=9, loc=loc)
        ax.tick_params(labelsize=10)
    fig.tight_layout()
    return fig

def run_vpd_exclusion(common_vars, baseline_results):
    features = [name for name in CFG["BASE_FEATURES"] if name != "VPD"]
    rows, curves = [], {}
    for event, mask_file in CFG["hw_mask_files"].items():
        LOGGER.info("VPD exclusion: %s", event)
        mask = _open_var(mask_file, CFG["hw_mask_var"], CFG["dim_map"])
        mask = _align_mask_to_target_grid(mask, common_vars["lat_tgt"], common_vars["lon_tgt"])
        labels = _build_labels_from_mask_and_O3(mask, common_vars["O3"], CFG["O3_THR"])
        X, y, meta = _stack_table(common_vars["predictors"], labels)
        Xtr0, ytr0, mtr0, Xva, yva, _, Xte, yte, _ = _time_split_8_1_1(X, y, meta, CFG["SPLIT"])
        Xtr, ytr, _, weights = _sample_training_rows(Xtr0, ytr0, mtr0, CFG["NEG_PER_POS"],
            CFG["NEG_CAP_PER_DAY"], CFG["NEG_IF_NO_POS_PER_DAY"], CFG["RNG_SEED"])
        if np.unique(ytr).size != 2:
            raise RuntimeError(f"{event}: the training period contains only one target class.")
        model = _fit_xgb(Xtr[features], ytr, weights, Xva[features], yva, CFG["RNG_SEED"])
        evaluation = _evaluate_xgb_test_set(model, Xte, yte, features, f"{event} without VPD")
        rng = np.random.default_rng(CFG["RNG_SEED"])
        ref_idx = np.sort(rng.choice(len(Xte), size=min(len(Xte), CFG["PLOT_SUBSAMPLE"]), replace=False))
        Xref = Xte.iloc[ref_idx].reset_index(drop=True)
        shap_values = _get_shap_values(model, Xref[features])
        hres = compute_hstar_for_feature(shap_values, Xref[features], "q", HStarParams(n_bins=CFG["HSTAR_N_BINS"], min_count=CFG["HSTAR_MIN_COUNT"], smooth_scale=CFG["HSTAR_SMOOTH_SCALE"]))
        base_h = baseline_results[event]["hstar"]
        base_eval = XGB_EVAL_RESULTS[event]
        rows.append({"event": event, "Hstar_baseline": base_h, "Hstar_without_VPD": hres["hstar"],
                     "Delta_Hstar": hres["hstar"] - base_h, "ROC_AUC_baseline": base_eval["ROC_AUC"],
                     "ROC_AUC_without_VPD": evaluation["ROC_AUC"], "Delta_ROC_AUC": evaluation["ROC_AUC"] - base_eval["ROC_AUC"],
                     "PR_AUC_baseline": base_eval["PR_AUC"], "PR_AUC_without_VPD": evaluation["PR_AUC"],
                     "Delta_PR_AUC": evaluation["PR_AUC"] - base_eval["PR_AUC"],
                     "Brier_baseline": base_eval["Brier_score"], "Brier_without_VPD": evaluation["Brier_score"],
                     "Delta_Brier": evaluation["Brier_score"] - base_eval["Brier_score"]})
        curves[event] = {"baseline": baseline_results[event], "without_VPD": hres}
        del model, X, y, meta, Xtr0, ytr0, mtr0, Xva, yva, Xte, yte, Xtr, ytr, weights, Xref, shap_values
        gc.collect()
    table = pd.DataFrame(rows)
    print("\nVPD-exclusion sensitivity (baseline versus model without VPD):")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), dpi=300)
    for ax, event in zip(axes, ("Hot-dry", "Warm-humid", "Hot-humid")):
        base, reduced = curves[event]["baseline"], curves[event]["without_VPD"]
        if base["xs"] is not None:
            ax.plot(base["xs"], base["ys"], color="black", lw=2, label="Baseline")
        if reduced["xs"] is not None:
            ax.plot(reduced["xs"], reduced["ys"], color="#d95f02", lw=2, ls="--", label="Without VPD")
        ax.axhline(0, color="0.4", ls=":", lw=1)
        for key, color in (("baseline", "black"), ("without_VPD", "#d95f02")):
            value = curves[event][key]["hstar"]
            if np.isfinite(value):
                ax.axvline(value, color=color, ls=":", lw=1)
        ax.set_title(event)
        ax.set_xlabel(r"Specific humidity (g kg$^{-1}$)")
        ax.set_ylabel("SHAP value of q")
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    _save_figure(fig, "Fig_S4_VPD_exclusion")
    return table

def _print_model_outputs(results):
    rows = []
    for event, result in results.items():
        rows.append({
            "event": event,
            "Hstar_g_kg": result["hstar"],
            "n_reference": len(result["H"]),
            "n_zero_crossings": len(_all_hstar_crossings(result["xs"], result["ys"]))
        })
    print("\n===== H* SUMMARY =====")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    metric_rows = [{key: XGB_EVAL_RESULTS[event][key] for key in
                    ("category", "n_test", "prevalence", "ROC_AUC", "PR_AUC", "Brier_score")}
                   for event in results]
    print("\n===== INDEPENDENT TEST-SET PERFORMANCE =====")
    print(pd.DataFrame(metric_rows).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if BOOTSTRAP_RESULTS:
        boot_rows = []
        for event, res in BOOTSTRAP_RESULTS.items():
            boot_rows.append({key: res.get(key) for key in (
                "category", "n_blocks", "n_bootstrap", "first_n_valid", "first_valid_fraction",
                "first_median", "first_SD", "first_CI95_lower", "first_CI95_upper",
                "second_n_valid", "second_valid_fraction", "second_median", "second_SD",
                "second_CI95_lower", "second_CI95_upper", "P_0_crossings", "P_exactly_1",
                "P_exactly_2", "P_3_or_more", "multiple_crossing_fraction")})
        print("\n===== H* BLOCK-BOOTSTRAP SUMMARY =====")
        print(pd.DataFrame(boot_rows).to_string(index=False, float_format=lambda value: f"{value:.4f}"))

def main():
    parser = argparse.ArgumentParser(description="Heatwave–ozone analysis for 2005–2024.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--show", action="store_true", help="Display figures after saving them.")
    args = parser.parse_args()
    global CFG
    CFG, _ = load_configuration(args.config)
    CFG["SHOW_PLOTS"] = args.show
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    validate_input_files()
    _prepare_output_dirs()
    common_vars = None
    hstar_results = {}
    if CFG["RUN_GAM"]:
        LOGGER.info("Running GAM analysis")
        gam_result = run_gam_analysis()
    else:
        gam_result = None
    if CFG["RUN_HSTAR"]:
        LOGGER.info("Loading H* predictors")
        common_vars = load_hstar_predictors()
        for event, mask_file in CFG["hw_mask_files"].items():
            hstar_results[event] = run_one_event(event, mask_file, common_vars)
        _print_model_outputs(hstar_results)
        fig, _ = plot_q_support_at_hstar_crossings(hstar_results)
        _save_figure(fig, "Fig_S3_q_sample_support")
        if BOOTSTRAP_RESULTS:
            try:
                fig, _ = plot_hstar_bootstrap_uncertainty(BOOTSTRAP_RESULTS)
                _save_figure(fig, "Fig_S1_Hstar_bootstrap_uncertainty")
            except RuntimeError as exc:
                LOGGER.warning("Bootstrap figure was not created: %s", exc)
        fig = plot_xgb_test_evaluation(XGB_EVAL_RESULTS)
        _save_figure(fig, "Fig_S2_XGBoost_test_evaluation")
        if gam_result is not None:
            fig = plot_main_figure(gam_result, hstar_results)
            _save_figure(fig, "Fig1_GAM_Hstar")
        if CFG["RUN_VPD_EXCLUSION"]:
            run_vpd_exclusion(common_vars, hstar_results)
    LOGGER.info("Analysis completed. Results: %s", CFG["OUT_DIR"])

if __name__ == "__main__":
    main()
