"""
backtest.py — Full Backtest with Trade Journal
===============================================
Runs a comprehensive backtest of the trained RL model on the TEST set (2025,
out-of-sample). Produces:
  - trade_journal.csv  : every trade, bar-by-bar
  - equity_curve.csv   : every bar of trading data with equity state
  - backtest_report.txt: professional summary report

This is the final verification step before live deployment.
Run via VS Code play button or:  python backtest.py
"""

import sys
import csv
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

# ── Project imports ────────────────────────────────────────────────────────────
from config import (
    CACHE_DIR, BEST_MODEL_PATH, RESULTS_DIR, LOGS_DIR,
    BACKTEST_LOG, TRADE_JOURNAL_CSV, EQUITY_CURVE_CSV, BACKTEST_REPORT,
    INITIAL_BALANCE, RISK_PER_TRADE, MONTHLY_EQUITY_RESET,
    FTMO_DAILY_DD_LIMIT, FTMO_MAX_DD_LIMIT,
    ALL_FEATURE_COLUMNS, OHLC_COLUMNS, TIMESTAMP_COLUMN, ATR_COLUMN,
)
from trading_env import TradingEnv

try:
    from sb3_contrib import RecurrentPPO
    from stable_baselines3.common.vec_env import DummyVecEnv
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e}")
    print("Install with:  pip install sb3-contrib stable-baselines3")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

BACKTEST_SPLIT = "test"
BACKTEST_MODEL = BEST_MODEL_PATH

# ══════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ══════════════════════════════════════════════════════════════════════════════

LOGS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

_log_lines: list[str] = []

def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    _log_lines.append(line)

def flush_log() -> None:
    with open(BACKTEST_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(_log_lines))

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def bars_to_hhmmss(n_bars: int) -> str:
    """Convert bar count (1-minute bars) to HH:MM string."""
    h, m = divmod(n_bars, 60)
    return f"{h:02d}:{m:02d}"


def session_from_hour(hour: int) -> str:
    if 0 <= hour < 7:
        return "Asia"
    elif 7 <= hour < 14:
        return "London"
    else:
        return "NY"


def weekday_name(ts) -> str:
    """Return weekday name from a numpy datetime64 or pd.Timestamp."""
    try:
        return pd.Timestamp(ts).day_name()
    except Exception:
        return "Unknown"


def sharpe(returns: list[float], risk_free: float = 0.0) -> float:
    arr = np.array(returns, dtype=float)
    if len(arr) < 2 or arr.std() == 0:
        return 0.0
    return float((arr.mean() - risk_free) / arr.std() * np.sqrt(252))


def sortino(returns: list[float], risk_free: float = 0.0) -> float:
    arr = np.array(returns, dtype=float)
    downside = arr[arr < risk_free]
    if len(downside) < 2 or downside.std() == 0:
        return 0.0
    return float((arr.mean() - risk_free) / downside.std() * np.sqrt(252))


def max_drawdown(equity_series: list[float]) -> float:
    """Return max drawdown as a positive fraction."""
    arr = np.array(equity_series, dtype=float)
    peak = np.maximum.accumulate(arr)
    dd = (peak - arr) / (peak + 1e-10)
    return float(dd.max()) if len(dd) > 0 else 0.0


def profit_factor(pnls: list[float]) -> float:
    wins = sum(p for p in pnls if p > 0)
    losses = sum(-p for p in pnls if p < 0)
    return wins / losses if losses > 0 else float("inf")


def r_bucket(r: float) -> str:
    if r < -2:
        return "<-2R"
    elif r < -1:
        return "-2R to -1R"
    elif r < 0:
        return "-1R to 0"
    elif r < 0.5:
        return "0 to 0.5R"
    elif r < 1:
        return "0.5R to 1R"
    elif r < 2:
        return "1R to 2R"
    elif r < 3:
        return "2R to 3R"
    else:
        return ">3R"


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD DATA & MODEL
# ══════════════════════════════════════════════════════════════════════════════

def load_data_and_model():
    """Load preprocessed test data and the trained model. Returns (data, model)."""
    cache_file = CACHE_DIR / "test_data.npz"
    model_file = BACKTEST_MODEL

    log("=" * 60)
    log("STEP 1: Loading data and model")
    log("=" * 60)

    # Check model
    if not model_file.exists():
        log(f"[ERROR] Model not found: {model_file}")
        log("  To generate the model, run train.py first.")
        log("  The best model is saved automatically during training.")
        flush_log()
        sys.exit(1)

    # Check data
    if not cache_file.exists():
        log(f"[ERROR] Test data cache not found: {cache_file}")
        log("  Run data_loader.py to generate the preprocessed cache.")
        flush_log()
        sys.exit(1)

    log(f"Loading test data from: {cache_file}")
    data = np.load(cache_file, allow_pickle=True)
    log(f"  Keys in cache: {list(data.keys())}")

    features      = data["features"]
    ohlc          = data["ohlc"]
    atr           = data["atr"]
    timestamps    = data["timestamps"]
    trading_days  = json.loads(data["trading_days"].item())
    monthly_bnd   = json.loads(data["monthly_boundaries"].item())

    log(f"  features shape  : {features.shape}")
    log(f"  ohlc shape      : {ohlc.shape}")
    log(f"  trading days    : {len(trading_days)}")
    log(f"  monthly groups  : {len(monthly_bnd)}")
    log(f"  timestamps range: {timestamps[0]} → {timestamps[-1]}")

    log(f"\nLoading model from: {model_file}")
    model = RecurrentPPO.load(str(model_file), device="cpu")
    log(f"  Model loaded successfully.")
    log(f"  Policy: {model.policy.__class__.__name__}")

    return features, ohlc, atr, timestamps, trading_days, monthly_bnd, model


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: CREATE ENVIRONMENT
# ══════════════════════════════════════════════════════════════════════════════

def create_env(features, ohlc, atr, timestamps, trading_days, monthly_bnd):
    log("\nSTEP 2: Creating environment")
    env = TradingEnv(
        features=features,
        ohlc=ohlc,
        atr=atr,
        timestamps=timestamps,
        trading_days=trading_days,
        monthly_boundaries=monthly_bnd,
        mode="test",
    )
    vec_env = DummyVecEnv([lambda: env])
    log(f"  TradingEnv created (mode=test)")
    return vec_env, env


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: RUN FULL BACKTEST
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest(vec_env, env, model, timestamps, ohlc, trading_days, monthly_bnd):
    log("\nSTEP 3: Running full backtest")
    log(f"  Total trading days: {len(trading_days)}")

    bar_records:   list[dict] = []
    trade_records: list[dict] = []

    # Running counters
    trade_number  = 0
    running_peak  = INITIAL_BALANCE
    running_max_dd = 0.0
    current_equity = INITIAL_BALANCE  # will be overwritten by env

    # Track open trade metadata (not available from info alone)
    open_trade_entry_ts  = None
    open_trade_entry_px  = None
    open_trade_sl        = None
    open_trade_lot       = None
    open_trade_direction = None
    open_trade_entry_step = None

    # LSTM hidden state
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)

    n_days = len(trading_days)
    current_month = None

    for day_i in range(n_days):
        day = trading_days[day_i]
        obs = vec_env.reset()
        episode_starts = np.ones((1,), dtype=bool)

        # Detect month change and reset running peak
        day_info = trading_days[day_i]
        day_month = day_info["date"][:7]  # "YYYY-MM"
        if day_month != current_month:
            current_month = day_month
            running_peak = env.equity  # Reset peak to new month's starting equity

        # Snapshot env state right after reset for entry tracking
        inner_env = env  # unwrapped inner env

        done = False
        step_in_day = 0

        while not done:
            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True,
            )
            episode_starts = np.zeros((1,), dtype=bool)

            # Record entry metadata before step (if position was just opened)
            pre_position = inner_env.position
            pre_entry_px = inner_env.entry_price
            pre_sl       = inner_env.stop_loss
            pre_lot      = inner_env.lot_size

            obs, reward, done_arr, info_arr = vec_env.step(action)
            done  = bool(done_arr[0])
            info  = info_arr[0]
            rew   = float(reward[0])

            # Current bar index in the global array
            cur_step = inner_env.current_step
            # Clamp to valid range for ohlc/timestamp indexing
            idx = min(cur_step, len(ohlc) - 1)

            ts_val  = timestamps[idx]
            o, h, l, c = float(ohlc[idx, 0]), float(ohlc[idx, 1]), float(ohlc[idx, 2]), float(ohlc[idx, 3])

            equity      = float(info["equity"])
            position    = int(info["position"])
            unreal_pnl  = float(info["unrealized_pnl"])
            daily_dd    = float(info["daily_drawdown"])
            act_val     = int(action[0])

            # Equity including unrealized for equity curve
            equity_with_unreal = equity + unreal_pnl

            # Update running peak/max_dd
            if equity_with_unreal > running_peak:
                running_peak = equity_with_unreal
            curr_dd = (running_peak - equity_with_unreal) / running_peak if running_peak > 0 else 0.0
            running_max_dd = max(running_max_dd, curr_dd)

            bar_records.append({
                "timestamp":      str(ts_val),
                "open":           f"{o:.2f}",
                "high":           f"{h:.2f}",
                "low":            f"{l:.2f}",
                "close":          f"{c:.2f}",
                "equity":         f"{equity_with_unreal:.2f}",
                "position":       position,
                "unrealized_pnl": f"{unreal_pnl:.2f}",
                "action":         act_val,
                "reward":         f"{rew:.6f}",
                "daily_drawdown": f"{daily_dd:.6f}",
            })

            # ── Track open-trade metadata ────────────────────────────────────
            # When a new trade was opened on this step, position changed from 0 → ±1
            if pre_position == 0 and inner_env.position != 0:
                # Opened this bar
                open_trade_entry_ts   = str(ts_val)
                open_trade_entry_px   = inner_env.entry_price
                open_trade_sl         = inner_env.stop_loss
                open_trade_lot        = inner_env.lot_size
                open_trade_direction  = inner_env.position
                open_trade_entry_step = cur_step

            # ── Record trade if closed ───────────────────────────────────────
            if info["trade_closed"]:
                trade_number += 1

                direction_str = "LONG" if info["trade_direction"] == 1 else "SHORT"
                pnl      = float(info["trade_pnl"])
                r_mult   = float(info["trade_r_multiple"])
                dur_bars = int(info["trade_duration"])

                # Exit reason
                if info["forced_close"]:
                    exit_reason = "FORCED_EOD"
                elif info["stop_loss_hit"]:
                    exit_reason = "STOP_LOSS"
                else:
                    exit_reason = "AGENT_CLOSE"

                # Entry session & weekday from open_trade_entry_ts
                try:
                    entry_pd = pd.Timestamp(open_trade_entry_ts)
                    entry_session = session_from_hour(entry_pd.hour)
                    entry_weekday = entry_pd.day_name()
                except Exception:
                    entry_session = "Unknown"
                    entry_weekday = "Unknown"

                # Determine exit price from trade info
                if exit_reason == "STOP_LOSS":
                    exit_price = open_trade_sl if open_trade_sl else (open_trade_entry_px - pnl / (open_trade_lot + 1e-10))
                elif exit_reason == "FORCED_EOD":
                    exit_price = float(ohlc[min(inner_env.episode_end_idx, len(ohlc)-1), 3])
                else:
                    # AGENT_CLOSE: closed at next bar open
                    exit_price = open_trade_entry_px + (pnl / (open_trade_lot + 1e-10)) if open_trade_direction == 1 else open_trade_entry_px - (pnl / (open_trade_lot + 1e-10))

                if running_peak > 0:
                    curr_max_dd_pct = (running_peak - equity) / running_peak
                    running_max_dd = max(running_max_dd, curr_max_dd_pct)

                trade_records.append({
                    "trade_number":    trade_number,
                    "entry_timestamp": open_trade_entry_ts or "",
                    "exit_timestamp":  str(ts_val),
                    "direction":       direction_str,
                    "entry_price":     f"{open_trade_entry_px:.2f}" if open_trade_entry_px else "",
                    "exit_price":      f"{exit_price:.2f}",
                    "stop_loss":       f"{open_trade_sl:.2f}" if open_trade_sl else "",
                    "lot_size":        f"{open_trade_lot:.2f}" if open_trade_lot else "",
                    "pnl_dollars":     f"{pnl:.2f}",
                    "r_multiple":      f"{r_mult:.4f}",
                    "duration_bars":   dur_bars,
                    "duration_time":   bars_to_hhmmss(dur_bars),
                    "exit_reason":     exit_reason,
                    "entry_session":   entry_session,
                    "entry_weekday":   entry_weekday,
                    "equity_after":    f"{equity:.2f}",
                    "running_max_dd":  f"{running_max_dd*100:.4f}",
                })

                # Reset open trade tracking
                open_trade_entry_ts   = None
                open_trade_entry_px   = None
                open_trade_sl         = None
                open_trade_lot        = None
                open_trade_direction  = None
                open_trade_entry_step = None

            step_in_day += 1

        if (day_i + 1) % 20 == 0 or (day_i + 1) == n_days:
            log(f"  Day {day_i+1}/{n_days} — trades so far: {trade_number}, equity: {equity:.2f}")

    log(f"\n  Backtest complete: {len(bar_records)} bars, {len(trade_records)} trades")
    return bar_records, trade_records


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: SAVE TRADE JOURNAL CSV
# ══════════════════════════════════════════════════════════════════════════════

JOURNAL_COLS = [
    "trade_number", "entry_timestamp", "exit_timestamp", "direction",
    "entry_price", "exit_price", "stop_loss", "lot_size",
    "pnl_dollars", "r_multiple", "duration_bars", "duration_time",
    "exit_reason", "entry_session", "entry_weekday",
    "equity_after", "running_max_dd",
]

def save_trade_journal(trade_records: list[dict]) -> None:
    log(f"\nSTEP 4: Saving trade journal")
    with open(TRADE_JOURNAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=JOURNAL_COLS)
        writer.writeheader()
        writer.writerows(trade_records)
    log(f"  Saved {len(trade_records)} trades → {TRADE_JOURNAL_CSV}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: SAVE EQUITY CURVE CSV
# ══════════════════════════════════════════════════════════════════════════════

EQUITY_COLS = [
    "timestamp", "open", "high", "low", "close",
    "equity", "position", "unrealized_pnl", "action", "reward", "daily_drawdown",
]

def save_equity_curve(bar_records: list[dict]) -> None:
    log(f"\nSTEP 5: Saving equity curve")
    with open(EQUITY_CURVE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EQUITY_COLS)
        writer.writeheader()
        writer.writerows(bar_records)
    log(f"  Saved {len(bar_records)} bars → {EQUITY_CURVE_CSV}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: COMPUTE BACKTEST REPORT METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(bar_records: list[dict], trade_records: list[dict]) -> dict:
    log("\nSTEP 6: Computing metrics")

    # Convert to DataFrames
    bars_df  = pd.DataFrame(bar_records)
    trades_df = pd.DataFrame(trade_records) if trade_records else pd.DataFrame(columns=JOURNAL_COLS)

    bars_df["equity"]      = bars_df["equity"].astype(float)
    bars_df["timestamp"]   = pd.to_datetime(bars_df["timestamp"])
    bars_df["position"]    = bars_df["position"].astype(int)
    bars_df["daily_drawdown"] = bars_df["daily_drawdown"].astype(float)

    if not trades_df.empty:
        trades_df["pnl_dollars"] = trades_df["pnl_dollars"].astype(float)
        trades_df["r_multiple"]  = trades_df["r_multiple"].astype(float)
        trades_df["equity_after"]= trades_df["equity_after"].astype(float)
        trades_df["entry_timestamp"] = pd.to_datetime(trades_df["entry_timestamp"])
        trades_df["exit_timestamp"]  = pd.to_datetime(trades_df["exit_timestamp"])

    eq_series = bars_df["equity"].tolist()
    pnls = trades_df["pnl_dollars"].tolist() if not trades_df.empty else []
    r_multiples = trades_df["r_multiple"].tolist() if not trades_df.empty else []

    # ── Core metrics ──────────────────────────────────────────────────────────
    total_trades = len(trades_df)
    wins  = [p for p in pnls if p > 0]
    losses= [p for p in pnls if p <= 0]
    win_rate   = len(wins) / total_trades * 100 if total_trades > 0 else 0.0
    pf         = profit_factor(pnls)
    avg_r      = float(np.mean(r_multiples)) if r_multiples else 0.0
    avg_win    = float(np.mean(wins))        if wins        else 0.0
    avg_loss   = float(np.mean(losses))      if losses      else 0.0

    # ── Equity curve analysis ─────────────────────────────────────────────────
    start_eq   = eq_series[0]  if eq_series else INITIAL_BALANCE
    end_eq     = eq_series[-1] if eq_series else INITIAL_BALANCE
    peak_eq    = max(eq_series) if eq_series else INITIAL_BALANCE
    trough_eq  = min(eq_series) if eq_series else INITIAL_BALANCE
    max_dd_val = max_drawdown(eq_series)

    # New equity highs
    running_peak = start_eq
    n_new_highs  = 0
    underwater_bars = 0
    for eq in eq_series:
        if eq > running_peak:
            running_peak = eq
            n_new_highs += 1
        if eq < running_peak:
            underwater_bars += 1
    time_underwater = underwater_bars / len(eq_series) * 100 if eq_series else 0.0

    # ── Daily drawdown stats ──────────────────────────────────────────────────
    max_daily_dd = bars_df["daily_drawdown"].max() * 100

    # ── Monthly returns ───────────────────────────────────────────────────────
    bars_df["year_month"] = bars_df["timestamp"].dt.to_period("M")

    monthly_rows = []
    for ym, grp in bars_df.groupby("year_month"):
        m_start_eq = float(grp["equity"].iloc[0])
        m_end_eq   = float(grp["equity"].iloc[-1])
        m_pnl      = m_end_eq - m_start_eq
        m_return   = m_pnl / INITIAL_BALANCE * 100  # relative to reset balance

        # Trades this month
        if not trades_df.empty:
            mask = (trades_df["exit_timestamp"].dt.to_period("M") == ym)
            m_trades = trades_df[mask]
            m_n_trades = len(m_trades)
            m_wins   = (m_trades["pnl_dollars"] > 0).sum()
            m_wr     = m_wins / m_n_trades * 100 if m_n_trades > 0 else 0.0
            m_pf     = profit_factor(m_trades["pnl_dollars"].tolist())
        else:
            m_n_trades = 0
            m_wr       = 0.0
            m_pf       = 0.0

        # Monthly max drawdown
        m_max_dd = max_drawdown(grp["equity"].tolist()) * 100

        # Monthly Sharpe (daily returns)
        grp2 = grp.copy()
        grp2["date"] = grp2["timestamp"].dt.date
        daily_close = grp2.groupby("date")["equity"].last()
        daily_rets = daily_close.pct_change().dropna().tolist()
        m_sharpe = sharpe(daily_rets) if len(daily_rets) >= 2 else 0.0

        monthly_rows.append({
            "month":      str(ym),
            "start_eq":   m_start_eq,
            "end_eq":     m_end_eq,
            "pnl":        m_pnl,
            "return_pct": m_return,
            "n_trades":   m_n_trades,
            "win_rate":   m_wr,
            "max_dd":     m_max_dd,
            "sharpe":     m_sharpe,
        })

    monthly_df = pd.DataFrame(monthly_rows)

    # ── Weekly performance ────────────────────────────────────────────────────
    weekly_rows = []
    if not trades_df.empty:
        trades_df["week_start"] = trades_df["exit_timestamp"].dt.to_period("W").apply(
            lambda p: str(p.start_time.date())
        )
        for ws, grp in trades_df.groupby("week_start"):
            w_pnl  = grp["pnl_dollars"].sum()
            w_n    = len(grp)
            w_wins = (grp["pnl_dollars"] > 0).sum()
            w_wr   = w_wins / w_n * 100 if w_n > 0 else 0.0
            weekly_rows.append({"week_start": ws, "pnl": w_pnl, "n_trades": w_n, "win_rate": w_wr})

    weekly_df = pd.DataFrame(weekly_rows) if weekly_rows else pd.DataFrame(
        columns=["week_start", "pnl", "n_trades", "win_rate"]
    )

    # ── R-multiple buckets ────────────────────────────────────────────────────
    bucket_order = ["<-2R", "-2R to -1R", "-1R to 0", "0 to 0.5R",
                    "0.5R to 1R", "1R to 2R", "2R to 3R", ">3R"]
    bucket_counts = {b: 0 for b in bucket_order}
    for r in r_multiples:
        bucket_counts[r_bucket(r)] += 1

    # ── Exit reason analysis ──────────────────────────────────────────────────
    exit_stats = {}
    if not trades_df.empty:
        for reason, grp in trades_df.groupby("exit_reason"):
            exit_stats[reason] = {
                "count":   len(grp),
                "total_pnl": grp["pnl_dollars"].sum(),
                "avg_r":   grp["r_multiple"].mean(),
            }

    # ── FTMO Compliance ───────────────────────────────────────────────────────
    ftmo = {}
    # Daily drawdown
    max_obs_daily_dd = bars_df["daily_drawdown"].max()
    ftmo["daily_dd_ok"]  = max_obs_daily_dd < FTMO_DAILY_DD_LIMIT
    ftmo["max_daily_dd"] = max_obs_daily_dd * 100

    # Monthly drawdown
    max_monthly_dd_val = monthly_df["max_dd"].max() if not monthly_df.empty else 0.0
    ftmo["monthly_dd_ok"]  = max_monthly_dd_val < (FTMO_MAX_DD_LIMIT * 100)
    ftmo["max_monthly_dd"] = max_monthly_dd_val

    # Profit target (10% monthly)
    PROFIT_TARGET = 0.10
    if not monthly_df.empty:
        profitable_months = (monthly_df["return_pct"] >= PROFIT_TARGET * 100).sum()
        ftmo["months_hitting_target"] = int(profitable_months)
        ftmo["profit_target_ok"] = profitable_months > 0
    else:
        ftmo["months_hitting_target"] = 0
        ftmo["profit_target_ok"] = False

    # Min trading days (4 per month)
    MIN_TRADING_DAYS = 4
    if not trades_df.empty:
        trades_df["ym"] = trades_df["exit_timestamp"].dt.to_period("M")
        min_days_check = True
        for ym_val, grp in trades_df.groupby("ym"):
            unique_days = grp["exit_timestamp"].dt.date.nunique()
            if unique_days < MIN_TRADING_DAYS:
                min_days_check = False
                break
        ftmo["min_trading_days_ok"] = min_days_check
    else:
        ftmo["min_trading_days_ok"] = False

    ftmo["overall_pass"] = all([
        ftmo["daily_dd_ok"],
        ftmo["monthly_dd_ok"],
        ftmo["min_trading_days_ok"],
    ])

    # ── Sharpe / Sortino (daily returns) ──────────────────────────────────────
    bars_df["date"] = bars_df["timestamp"].dt.date
    daily_eq = bars_df.groupby("date")["equity"].last()
    daily_rets_all = daily_eq.pct_change().dropna().tolist()
    sharpe_val  = sharpe(daily_rets_all)
    sortino_val = sortino(daily_rets_all)

    # ── Risk of ruin ──────────────────────────────────────────────────────────
    win_rate_frac = len(wins) / total_trades if total_trades > 0 else 0.0
    loss_rate_frac= 1.0 - win_rate_frac
    kelly    = 0.0
    ror      = 1.0
    if win_rate_frac > 0 and loss_rate_frac > 0 and wins and losses:
        avg_win_abs  = abs(float(np.mean(wins)))
        avg_loss_abs = abs(float(np.mean(losses)))
        if avg_loss_abs > 0:
            payoff = avg_win_abs / avg_loss_abs
            kelly = win_rate_frac - (loss_rate_frac / payoff)
            if kelly > 0:
                ror = ((1 - kelly) / (1 + kelly)) ** (INITIAL_BALANCE / avg_loss_abs)
            else:
                ror = 1.0

    # ── Avg monthly return ────────────────────────────────────────────────────
    avg_monthly_return = float(monthly_df["return_pct"].mean()) if not monthly_df.empty else 0.0

    return {
        # summary
        "total_trades":  total_trades,
        "win_rate":      win_rate,
        "profit_factor": pf,
        "avg_r":         avg_r,
        "avg_win":       avg_win,
        "avg_loss":      avg_loss,
        "sharpe":        sharpe_val,
        "sortino":       sortino_val,
        "max_daily_dd":  max_daily_dd,
        "max_overall_dd": max_dd_val * 100,
        "avg_monthly_return": avg_monthly_return,
        # equity curve
        "start_eq":       start_eq,
        "end_eq":         end_eq,
        "peak_eq":        peak_eq,
        "trough_eq":      trough_eq,
        "n_new_highs":    n_new_highs,
        "time_underwater": time_underwater,
        # DataFrames
        "monthly_df":     monthly_df,
        "weekly_df":      weekly_df,
        # distributions
        "bucket_counts":  bucket_counts,
        "bucket_order":   bucket_order,
        "exit_stats":     exit_stats,
        # FTMO
        "ftmo":           ftmo,
        # risk
        "kelly":          kelly,
        "ror":            ror,
        # raw
        "trades_df":      trades_df,
        "n_months":       len(monthly_df),
    }


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: WRITE COMPLETE REPORT
# ══════════════════════════════════════════════════════════════════════════════

SEP1 = "═" * 72
SEP2 = "─" * 72


def fmt_monthly_table(monthly_df: pd.DataFrame) -> str:
    if monthly_df.empty:
        return "  No monthly data available.\n"
    header = (
        f"  {'Month':<9} {'Start Eq':>10} {'End Eq':>10} {'P&L ($)':>10} "
        f"{'Return':>8} {'Trades':>6} {'WinRate':>8} {'MaxDD':>7} {'Sharpe':>7}\n"
    )
    divider = "  " + "-" * 69 + "\n"
    rows = header + divider
    for _, r in monthly_df.iterrows():
        sign = "+" if r["pnl"] >= 0 else ""
        ret_sign = "+" if r["return_pct"] >= 0 else ""
        rows += (
            f"  {r['month']:<9} "
            f"{r['start_eq']:>10.2f} "
            f"{r['end_eq']:>10.2f} "
            f"{sign}{r['pnl']:>9.2f} "
            f"{ret_sign}{r['return_pct']:>6.2f}% "
            f"{int(r['n_trades']):>6} "
            f"{r['win_rate']:>7.1f}% "
            f"{r['max_dd']:>6.2f}% "
            f"{r['sharpe']:>7.2f}\n"
        )
    return rows


def fmt_weekly_table(weekly_df: pd.DataFrame) -> str:
    if weekly_df.empty:
        return "  No weekly data available.\n"
    header = f"  {'Week Start':<12} {'P&L ($)':>10} {'Trades':>7} {'Win Rate':>9}\n"
    divider = "  " + "-" * 42 + "\n"
    rows = header + divider
    for _, r in weekly_df.iterrows():
        sign = "+" if r["pnl"] >= 0 else ""
        rows += (
            f"  {r['week_start']:<12} {sign}{r['pnl']:>9.2f} "
            f"{int(r['n_trades']):>7} {r['win_rate']:>8.1f}%\n"
        )
    return rows


def fmt_r_distribution(bucket_counts: dict, bucket_order: list, total: int) -> str:
    lines = ""
    for b in bucket_order:
        cnt = bucket_counts[b]
        pct = cnt / total * 100 if total > 0 else 0.0
        bar = "█" * int(pct / 2)
        lines += f"  {b:<16} {cnt:>5}  ({pct:>5.1f}%)  {bar}\n"
    return lines


def write_report(metrics: dict, bar_records: list[dict], timestamps) -> None:
    log("\nSTEP 7: Writing backtest report")
    m = metrics

    gen_time   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ts_start   = bar_records[0]["timestamp"]  if bar_records else "N/A"
    ts_end     = bar_records[-1]["timestamp"] if bar_records else "N/A"

    ftmo = m["ftmo"]
    ftmo_verdict = "✅ PASS" if ftmo["overall_pass"] else "❌ FAIL"

    lines = []
    def w(s: str = "") -> None:
        lines.append(s)

    # ── Header ─────────────────────────────────────────────────────────────
    w(SEP1)
    w("  RL TRADING AGENT — FULL BACKTEST REPORT")
    w(f"  Generated : {gen_time}")
    w(f"  Model     : {BACKTEST_MODEL}")
    w(f"  Data Split: {BACKTEST_SPLIT.upper()} (out-of-sample, 2025)")
    w(f"  Date Range: {ts_start}  →  {ts_end}")
    w(SEP1)

    # ── Executive summary ──────────────────────────────────────────────────
    w()
    w("EXECUTIVE SUMMARY")
    w(SEP2)
    sign = "+" if m["end_eq"] >= m["start_eq"] else ""
    net_pnl = m["end_eq"] - m["start_eq"]
    net_ret  = net_pnl / INITIAL_BALANCE * 100
    w(
        f"  The agent traded {len(bar_records):,} bars across {m['n_months']} calendar months "
        f"in 2025 (out-of-sample test period), executing {m['total_trades']} complete trades. "
        f"The account grew from ${m['start_eq']:,.2f} to ${m['end_eq']:,.2f}, a net P&L of "
        f"{sign}${net_pnl:,.2f} ({sign}{net_ret:.2f}%). Win rate was {m['win_rate']:.1f}% "
        f"with a profit factor of {m['profit_factor']:.2f} and average R-multiple of "
        f"{m['avg_r']:.4f}R. The Sharpe ratio was {m['sharpe']:.2f} and maximum observed "
        f"daily drawdown was {m['max_daily_dd']:.2f}%. "
        f"FTMO compliance verdict: {ftmo_verdict}."
    )

    # ── Core performance metrics ───────────────────────────────────────────
    w()
    w("CORE PERFORMANCE METRICS")
    w(SEP2)
    w(f"  Total Trades           : {m['total_trades']}")
    w(f"  Win Rate               : {m['win_rate']:.2f}%")
    w(f"  Profit Factor          : {m['profit_factor']:.2f}")
    w(f"  Average R-Multiple     : {m['avg_r']:.4f}R")
    w(f"  Average Win            : ${m['avg_win']:.2f}")
    w(f"  Average Loss           : ${m['avg_loss']:.2f}")
    w(f"  Sharpe Ratio (daily)   : {m['sharpe']:.2f}")
    w(f"  Sortino Ratio (daily)  : {m['sortino']:.2f}")
    w(f"  Max Daily Drawdown     : {m['max_daily_dd']:.2f}%")
    w(f"  Max Overall Drawdown   : {m['max_overall_dd']:.2f}%")
    w(f"  Avg Monthly Return     : {m['avg_monthly_return']:+.2f}%")

    # ── Equity curve analysis ──────────────────────────────────────────────
    w()
    w("EQUITY CURVE ANALYSIS")
    w(SEP2)
    w(f"  Starting Equity        : ${m['start_eq']:,.2f}")
    w(f"  Ending Equity          : ${m['end_eq']:,.2f}")
    w(f"  Peak Equity            : ${m['peak_eq']:,.2f}")
    w(f"  Trough Equity          : ${m['trough_eq']:,.2f}")
    w(f"  New Equity Highs       : {m['n_new_highs']}")
    w(f"  Time Underwater        : {m['time_underwater']:.2f}% of bars")
    w(f"  Total Bars Analysed    : {len(bar_records):,}")

    # ── Monthly performance table ──────────────────────────────────────────
    w()
    w("MONTHLY PERFORMANCE")
    w(SEP2)
    w(fmt_monthly_table(m["monthly_df"]))

    # ── Weekly performance table ───────────────────────────────────────────
    w()
    w("WEEKLY PERFORMANCE")
    w(SEP2)
    w(fmt_weekly_table(m["weekly_df"]))

    # ── Trade quality distribution ─────────────────────────────────────────
    w()
    w("TRADE QUALITY DISTRIBUTION (R-Multiple Buckets)")
    w(SEP2)
    w(fmt_r_distribution(m["bucket_counts"], m["bucket_order"], m["total_trades"]))

    # ── Exit reason analysis ───────────────────────────────────────────────
    w()
    w("EXIT REASON ANALYSIS")
    w(SEP2)
    if m["exit_stats"]:
        w(f"  {'Exit Reason':<15} {'Count':>6} {'Total P&L':>12} {'Avg R':>8}")
        w("  " + "-" * 45)
        for reason, st in m["exit_stats"].items():
            sign = "+" if st["total_pnl"] >= 0 else ""
            w(
                f"  {reason:<15} {st['count']:>6} "
                f"  {sign}${st['total_pnl']:>9.2f} "
                f"  {st['avg_r']:>7.4f}R"
            )
    else:
        w("  No trade data.")

    # ── FTMO compliance ────────────────────────────────────────────────────
    w()
    w("FTMO COMPLIANCE CHECK")
    w(SEP2)
    tick = lambda ok: "✅ PASS" if ok else "❌ FAIL"
    w(f"  Daily Drawdown   (limit 5%)  : {tick(ftmo['daily_dd_ok'])}  "
      f"(observed max: {ftmo['max_daily_dd']:.2f}%)")
    w(f"  Monthly Drawdown (limit 10%) : {tick(ftmo['monthly_dd_ok'])}  "
      f"(observed max: {ftmo['max_monthly_dd']:.2f}%)")
    w(f"  Min Trading Days (4/month)   : {tick(ftmo['min_trading_days_ok'])}")
    w(f"  Months Hitting 10% Target    : {ftmo['months_hitting_target']} / {m['n_months']}")
    w()
    w(f"  ╔══════════════════════════════════╗")
    w(f"  ║  OVERALL FTMO VERDICT: {ftmo_verdict:<8}  ║")
    w(f"  ╚══════════════════════════════════╝")

    # ── Risk of ruin ───────────────────────────────────────────────────────
    w()
    w("RISK OF RUIN ESTIMATE")
    w(SEP2)
    w(f"  Kelly Fraction         : {m['kelly']:.4f}  "
      f"({'positive edge' if m['kelly'] > 0 else 'no edge — review strategy'})")
    w(f"  Risk of Ruin Estimate  : {m['ror']*100:.4f}%"
      f"  ({'extremely low' if m['ror'] < 0.01 else 'moderate — caution advised' if m['ror'] < 0.1 else 'HIGH — review sizing'})")

    # ── Footer ─────────────────────────────────────────────────────────────
    w()
    w(SEP1)
    w(f"  Report generated at: {gen_time}")
    w(f"  Trade journal      : {TRADE_JOURNAL_CSV}")
    w(f"  Equity curve       : {EQUITY_CURVE_CSV}")
    w(SEP1)

    report_text = "\n".join(lines)
    with open(BACKTEST_REPORT, "w", encoding="utf-8") as f:
        f.write(report_text)
    log(f"  Report written → {BACKTEST_REPORT}")

    # ── Console condensed summary ──────────────────────────────────────────
    print()
    print(SEP1)
    print("  BACKTEST RESULTS SUMMARY (2025 Out-of-Sample)")
    print(SEP1)
    print(f"  {'Total Months':<26}: {m['n_months']}")
    print(f"  {'Total Trades':<26}: {m['total_trades']}")
    print(f"  {'Win Rate':<26}: {m['win_rate']:.1f}%")
    print(f"  {'Profit Factor':<26}: {m['profit_factor']:.2f}")
    print(f"  {'Average R-Multiple':<26}: {m['avg_r']:.4f}")
    print(f"  {'Sharpe Ratio':<26}: {m['sharpe']:.2f}")
    print(f"  {'Sortino Ratio':<26}: {m['sortino']:.2f}")
    print(f"  {'Max Daily Drawdown':<26}: {m['max_daily_dd']:.2f}%")
    print(f"  {'Max Monthly Drawdown':<26}: {m['max_overall_dd']:.2f}%")
    print(f"  {'Avg Monthly Return':<26}: {m['avg_monthly_return']:+.2f}%")
    print(f"  {'FTMO Compliance':<26}: {ftmo_verdict}")
    print(SEP1)
    print(f"  Full report  : {BACKTEST_REPORT}")
    print(f"  Trade journal: {TRADE_JOURNAL_CSV}")
    print(f"  Equity curve : {EQUITY_CURVE_CSV}")
    print(SEP1)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    log(f"backtest.py starting — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Split  : {BACKTEST_SPLIT}")
    log(f"  Model  : {BACKTEST_MODEL}")

    # Step 1
    features, ohlc, atr, timestamps, trading_days, monthly_bnd, model = load_data_and_model()

    # Step 2
    vec_env, env = create_env(features, ohlc, atr, timestamps, trading_days, monthly_bnd)

    # Step 3
    bar_records, trade_records = run_backtest(
        vec_env, env, model, timestamps, ohlc, trading_days, monthly_bnd
    )

    # Step 4
    save_trade_journal(trade_records)

    # Step 5
    save_equity_curve(bar_records)

    # Step 6
    metrics = compute_metrics(bar_records, trade_records)

    # Step 7
    write_report(metrics, bar_records, timestamps)

    flush_log()
    log("backtest.py complete.")


if __name__ == "__main__":
    main()