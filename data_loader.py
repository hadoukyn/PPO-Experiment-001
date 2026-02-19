"""
data_loader.py
==============
Load the raw parquet dataset, apply all filters and preprocessing,
compute trading day / monthly boundaries, and save preprocessed numpy
arrays to the cache directory for fast loading by downstream scripts.

Run via VS Code play button (self-contained; imports config.py).
"""

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════════════════

import sys
import json
import datetime
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    INPUT_PARQUET,
    LOGS_DIR,
    CACHE_DIR,
    TIMESTAMP_COLUMN,
    OHLC_COLUMNS,
    ALL_FEATURE_COLUMNS,
    EXCLUDED_FROM_OBS,
    TRADING_HOURS,
    TRAIN_START,
    TRAIN_END,
    VAL_START,
    VAL_END,
    TEST_START,
    TEST_END,
    EPSILON,
)

# ═══════════════════════════════════════════════════════════════════════════════
# LOGGER
# ═══════════════════════════════════════════════════════════════════════════════

class Logger:
    """Writes timestamped, categorised messages to console and a log file."""

    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(log_path, "w", encoding="utf-8")
        self._counts = {"INFO": 0, "PASS": 0, "WARN": 0, "FAIL": 0}
        self._fail_occurred = False

    def _write(self, level: str, msg: str):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level}] {msg}"
        print(line)
        self._file.write(line + "\n")
        self._file.flush()
        self._counts[level] = self._counts.get(level, 0) + 1
        if level == "FAIL":
            self._fail_occurred = True

    def info(self, msg):  self._write("INFO", msg)
    def ok(self, msg):    self._write("PASS", msg)
    def warn(self, msg):  self._write("WARN", msg)
    def fail(self, msg):  self._write("FAIL", msg)

    def summary(self):
        self._write("INFO", "─" * 60)
        self._write("INFO", "SUMMARY")
        for k, v in self._counts.items():
            self._write("INFO", f"  {k}: {v}")
        self._write("INFO", "─" * 60)
        self._file.close()
        if self._fail_occurred:
            sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _minutes(h: int, m: int) -> int:
    return h * 60 + m


def _row_in_trading_hours(row_time, weekday: int) -> bool:
    """Return True if row_time falls within the valid trading window."""
    sh, sm, eh, em, fch, fcm = TRADING_HOURS[weekday]
    row_min   = _minutes(row_time.hour, row_time.minute)
    start_min = _minutes(sh, sm)
    end_min   = _minutes(eh, em)
    return start_min <= row_min < end_min


def _ts_in_range(timestamps: np.ndarray, start: str, end: str) -> np.ndarray:
    """Boolean mask for timestamps in [start_date, end_date] (inclusive of both dates)."""
    start_dt = np.datetime64(start)
    # Add 1 day to end to make the end date fully inclusive
    end_dt = np.datetime64(end) + np.timedelta64(1, 'D')
    return (timestamps >= start_dt) & (timestamps < end_dt)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    script_start = time.time()
    log = Logger(LOGS_DIR / "data_loader_log.txt")
    log.info("=" * 60)
    log.info("data_loader.py — starting preprocessing pipeline")
    log.info("=" * 60)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ── EXPECTED COLUMNS ────────────────────────────────────────────────────
    EXPECTED_COLUMNS = (
        [TIMESTAMP_COLUMN]
        + OHLC_COLUMNS
        + ALL_FEATURE_COLUMNS
        + EXCLUDED_FROM_OBS
    )

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 1: LOAD PARQUET
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 1/13 — Loading parquet file")
    log.info(f"  Path: {INPUT_PARQUET}")

    df = pd.read_parquet(INPUT_PARQUET)
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN])

    log.info(f"  Shape         : {df.shape}")
    log.info(f"  Columns       : {df.shape[1]}")
    log.info(f"  Memory usage  : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    log.info(f"  Date range    : {df[TIMESTAMP_COLUMN].min()} → {df[TIMESTAMP_COLUMN].max()}")

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        log.fail(f"  Missing columns: {missing}")
        log.summary()
        return
    log.ok(f"  All {len(EXPECTED_COLUMNS)} expected columns present.")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 2: FILTER WEEKENDS
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 2/13 — Filtering weekend rows")

    ts_col = TIMESTAMP_COLUMN
    before = len(df)
    df = df[df[ts_col].dt.dayofweek < 5].reset_index(drop=True)
    removed = before - len(df)

    log.info(f"  Removed {removed:,} weekend rows")
    log.ok(f"  Shape after filter: {df.shape} | "
           f"{df[ts_col].min()} → {df[ts_col].max()}")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 3: FILTER TRADING HOURS
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 3/13 — Filtering out-of-hours rows")

    before = len(df)
    weekdays = df[ts_col].dt.dayofweek.values
    times    = df[ts_col].dt.time.values    # numpy array of datetime.time

    # Vectorised per-weekday filter
    mask = np.zeros(len(df), dtype=bool)
    for wd in range(5):
        sh, sm, eh, em, fch, fcm = TRADING_HOURS[wd]
        start_min = _minutes(sh, sm)
        end_min   = _minutes(eh, em)
        wd_mask   = weekdays == wd
        row_mins  = np.array(
            [_minutes(t.hour, t.minute) for t in times[wd_mask]], dtype=np.int32
        )
        valid = (row_mins >= start_min) & (row_mins < end_min)
        idx   = np.where(wd_mask)[0][valid]
        mask[idx] = True

    df = df[mask].reset_index(drop=True)
    removed = before - len(df)

    log.info(f"  Removed {removed:,} out-of-hours rows")
    log.ok(f"  Shape after filter: {df.shape}")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 4: DROP EXCLUDED FEATURES
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 4/13 — Dropping excluded feature columns")

    # Step 4: Drop excluded features EXCEPT ATR_14 (needed for stop-loss)
    for col in EXCLUDED_FROM_OBS:
        if col == "ATR_14":
            continue  # Keep ATR_14 — it's extracted separately in Step 7
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            log.info(f"  Dropped: {col}")
        else:
            log.warn(f"  Column '{col}' not found (already absent)")

    if "ATR_14" not in df.columns:
        log.fail("  ATR_14 column is missing — required for stop-loss calculation")
        log.summary()
        return
    else:
        log.ok(f"  ATR_14 confirmed present. Remaining columns: {df.shape[1]}")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 5: IDENTIFY TRADING DAY BOUNDARIES
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 5/13 — Computing trading day boundaries")

    dates = df[ts_col].dt.date.values
    unique_dates = sorted(set(dates))
    trading_days = []

    for date_obj in unique_dates:
        date_mask = dates == date_obj
        idxs      = np.where(date_mask)[0]
        start_idx = int(idxs[0])
        end_idx   = int(idxs[-1])
        weekday   = date_obj.weekday()

        sh, sm, eh, em, fc_h, fc_m = TRADING_HOURS[weekday]
        fc_min     = _minutes(fc_h, fc_m)

        # Last bar at or before force-close time
        row_mins = np.array(
            [_minutes(df[ts_col].iloc[i].hour, df[ts_col].iloc[i].minute)
             for i in idxs],
            dtype=np.int32,
        )
        eligible = row_mins <= fc_min
        if eligible.any():
            force_close_idx = int(idxs[np.where(eligible)[0][-1]])
        else:
            force_close_idx = start_idx

        trading_days.append({
            "date":            str(date_obj),
            "weekday":         weekday,
            "start_idx":       start_idx,
            "end_idx":         end_idx,
            "force_close_idx": force_close_idx,
        })

    bars_per_day = [d["end_idx"] - d["start_idx"] + 1 for d in trading_days]
    log.info(f"  Total trading days : {len(trading_days)}")
    log.info(f"  Avg bars / day     : {np.mean(bars_per_day):.1f}")
    log.info(f"  Min bars / day     : {min(bars_per_day)}")
    log.info(f"  Max bars / day     : {max(bars_per_day)}")
    log.ok("  Trading day boundaries computed.")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 6: IDENTIFY MONTHLY BOUNDARIES
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 6/13 — Computing monthly boundaries")

    from collections import defaultdict
    month_map = defaultdict(list)
    for i, td in enumerate(trading_days):
        date_obj = datetime.date.fromisoformat(td["date"])
        month_map[(date_obj.year, date_obj.month)].append(i)

    monthly_boundaries = [
        {"year": yr, "month": mo, "day_indices": idxs}
        for (yr, mo), idxs in sorted(month_map.items())
    ]

    days_per_month = [len(m["day_indices"]) for m in monthly_boundaries]
    log.info(f"  Total months       : {len(monthly_boundaries)}")
    log.info(f"  Avg trading days/mo: {np.mean(days_per_month):.1f}")
    log.ok("  Monthly boundaries computed.")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 7: EXTRACT FEATURE ARRAYS
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 7/13 — Extracting numpy arrays")

    features_raw = df[ALL_FEATURE_COLUMNS].values.astype(np.float32)
    atr_raw      = df["ATR_14"].values.astype(np.float32)
    ohlc_raw     = df[OHLC_COLUMNS].values.astype(np.float32)
    timestamps   = df[ts_col].values.astype("datetime64[ns]")

    log.info(f"  features shape : {features_raw.shape}")
    log.info(f"  atr shape      : {atr_raw.shape}")
    log.info(f"  ohlc shape     : {ohlc_raw.shape}")
    log.info(f"  timestamps     : {timestamps.shape}")
    log.ok("  Arrays extracted.")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 8: COMPUTE TRAINING SET STATISTICS
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 8/13 — Computing training set normalization statistics")

    train_mask = _ts_in_range(timestamps, TRAIN_START, TRAIN_END)
    if train_mask.sum() == 0:
        log.fail("  No training rows found — check TRAIN_START / TRAIN_END in config.")
        log.summary()
        return

    train_features = features_raw[train_mask]
    log.info(f"  Training rows: {train_mask.sum():,}")

    clip_lower = np.percentile(train_features, 1,  axis=0).astype(np.float32)
    clip_upper = np.percentile(train_features, 99, axis=0).astype(np.float32)

    # Winsorize training features for stat computation
    train_winsorized = np.clip(train_features, clip_lower, clip_upper)
    train_mean = train_winsorized.mean(axis=0).astype(np.float32)
    train_std  = train_winsorized.std(axis=0).astype(np.float32)

    log.ok(f"  Percentiles, mean, std computed on {train_mask.sum():,} training rows.")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 9: WINSORIZE FEATURES
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 9/13 — Winsorizing features (clip to [1st, 99th] pct from train)")

    features_winsorized = np.clip(features_raw, clip_lower, clip_upper)

    for i, fname in enumerate(ALL_FEATURE_COLUMNS):
        n_clipped = int(
            np.sum(features_raw[:, i] < clip_lower[i])
            + np.sum(features_raw[:, i] > clip_upper[i])
        )
        if n_clipped > 0:
            log.info(f"  {fname}: {n_clipped:,} values clipped")

    log.ok("  Winsorization complete.")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 10: Z-SCORE NORMALIZE FEATURES
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 10/13 — Z-score normalizing features")

    features_norm = ((features_winsorized - train_mean) /
                     (train_std + EPSILON)).astype(np.float32)

    # Post-normalization check on training slice
    train_norm_check = features_norm[train_mask]
    log.info(f"  Train norm mean  : min={train_norm_check.mean(axis=0).min():.4f}  "
             f"max={train_norm_check.mean(axis=0).max():.4f}  (expect ~0)")
    log.info(f"  Train norm std   : min={train_norm_check.std(axis=0).min():.4f}  "
             f"max={train_norm_check.std(axis=0).max():.4f}  (expect ~1)")
    log.ok("  Normalization complete.")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 11: SPLIT AND SAVE
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 11/13 — Splitting and saving .npz files")

    splits = {
        "train": (TRAIN_START, TRAIN_END),
        "val":   (VAL_START,   VAL_END),
        "test":  (TEST_START,  TEST_END),
    }

    for split_name, (s_start, s_end) in splits.items():
        mask = _ts_in_range(timestamps, s_start, s_end)
        rows = np.where(mask)[0]
        if len(rows) == 0:
            log.warn(f"  {split_name}: 0 rows found — skipping save")
            continue

        s_features    = features_norm[mask]
        s_atr         = atr_raw[mask]
        s_ohlc        = ohlc_raw[mask]
        s_timestamps  = timestamps[mask]

        row_to_new = {old: new for new, old in enumerate(rows)}

        # Remap trading_days to this split
        s_trading_days = []
        s_td_map = {}
        for global_i, td in enumerate(trading_days):
            if td["start_idx"] in row_to_new and td["end_idx"] in row_to_new:
                new_td = {
                    "date":            td["date"],
                    "weekday":         td["weekday"],
                    "start_idx":       row_to_new[td["start_idx"]],
                    "end_idx":         row_to_new[td["end_idx"]],
                    "force_close_idx": row_to_new.get(td["force_close_idx"],
                                                      row_to_new[td["end_idx"]]),
                }
                s_td_map[global_i] = len(s_trading_days)
                s_trading_days.append(new_td)

        # Remap monthly_boundaries
        s_monthly = []
        for mb in monthly_boundaries:
            remapped = [s_td_map[gi] for gi in mb["day_indices"] if gi in s_td_map]
            if remapped:
                s_monthly.append({
                    "year":        mb["year"],
                    "month":       mb["month"],
                    "day_indices": remapped,
                })

        out_path = CACHE_DIR / f"{split_name}_data.npz"
        np.savez_compressed(
            out_path,
            features        = s_features,
            atr             = s_atr,
            ohlc            = s_ohlc,
            timestamps      = s_timestamps,
            trading_days    = np.array(json.dumps(s_trading_days)),
            monthly_boundaries = np.array(json.dumps(s_monthly)),
        )

        size_mb = out_path.stat().st_size / 1e6
        log.ok(f"  Saved {split_name}_data.npz | rows={len(s_features):,} | "
               f"days={len(s_trading_days)} | months={len(s_monthly)} | {size_mb:.1f} MB")

    # Save scaler params
    scaler_path = CACHE_DIR / "scaler_params.npz"
    np.savez_compressed(
        scaler_path,
        clip_lower    = clip_lower,
        clip_upper    = clip_upper,
        mean          = train_mean,
        std           = train_std,
        feature_names = np.array(ALL_FEATURE_COLUMNS),
    )
    log.ok(f"  Saved scaler_params.npz ({scaler_path.stat().st_size / 1e3:.1f} KB)")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 12: FINAL VERIFICATION
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 12/13 — Verifying saved files")

    for split_name in ("train", "val", "test"):
        path = CACHE_DIR / f"{split_name}_data.npz"
        if not path.exists():
            log.warn(f"  {split_name}: file not found, skipping verification")
            continue

        data = np.load(path, allow_pickle=True)
        f  = data["features"]
        at = data["atr"]
        oc = data["ohlc"]

        # Shape checks
        if f.ndim == 2 and f.shape[1] == len(ALL_FEATURE_COLUMNS):
            log.ok(f"  {split_name} features shape OK: {f.shape}")
        else:
            log.fail(f"  {split_name} features shape WRONG: {f.shape}")

        # NaN / Inf
        if not np.isnan(f).any():
            log.ok(f"  {split_name} features: no NaN")
        else:
            log.fail(f"  {split_name} features: NaN detected!")

        if not np.isinf(f).any():
            log.ok(f"  {split_name} features: no Inf")
        else:
            log.fail(f"  {split_name} features: Inf detected!")

        # ATR positive
        if (at > 0).all():
            log.ok(f"  {split_name} ATR: all positive")
        else:
            log.warn(f"  {split_name} ATR: {(at <= 0).sum()} non-positive values")

        # OHLC relationships: High >= Low
        if (oc[:, 1] >= oc[:, 2]).all():
            log.ok(f"  {split_name} OHLC: High >= Low holds")
        else:
            log.fail(f"  {split_name} OHLC: High < Low violation!")

        # OHLC: Close within [Low, High]
        if ((oc[:, 3] >= oc[:, 2]) & (oc[:, 3] <= oc[:, 1])).all():
            log.ok(f"  {split_name} OHLC: Close within [Low, High]")
        else:
            log.warn(f"  {split_name} OHLC: some Close outside [Low, High]")

        # Trading day count
        td_loaded = json.loads(str(data["trading_days"]))
        log.info(f"  {split_name} trading days: {len(td_loaded)}")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 13: SUMMARY TABLE
    # ═══════════════════════════════════════════════════════════════════════
    log.info("─" * 60)
    log.info("Step 13/13 — Final summary")

    header = f"{'Split':<8} {'Rows':>10} {'Days':>6} {'Months':>7} {'Date Start':<12} {'Date End':<12} {'FeatMean':>10} {'FeatStd':>9} {'MB':>7}"
    log.info(header)
    log.info("-" * len(header))

    for split_name in ("train", "val", "test"):
        path = CACHE_DIR / f"{split_name}_data.npz"
        if not path.exists():
            continue
        data  = np.load(path, allow_pickle=True)
        f     = data["features"]
        ts_s  = data["timestamps"]
        td_l  = json.loads(str(data["trading_days"]))
        mb_l  = json.loads(str(data["monthly_boundaries"]))
        mb_sz = path.stat().st_size / 1e6

        date_start = str(ts_s[0])[:10] if len(ts_s) else "N/A"
        date_end   = str(ts_s[-1])[:10] if len(ts_s) else "N/A"
        row_str = f"{f.shape[0]:>10,} {len(td_l):>6} {len(mb_l):>7} {date_start:<12} {date_end:<12} {f.mean():>10.4f} {f.std():>9.4f} {mb_sz:>7.1f}"
        log.info(f"{split_name:<8} {row_str}")

    elapsed = time.time() - script_start
    log.info(f"\n  Total elapsed time: {elapsed:.1f}s")
    log.ok("Pipeline complete.")
    log.summary()


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()