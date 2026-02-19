"""
evaluate.py — Model Evaluation Script
======================================
Load a trained RecurrentPPO model, run it deterministically on the validation
(or test) set, compute comprehensive trading-performance metrics, and write a
detailed report to EVALUATION_LOG.

Usage
-----
  Run via VS Code play button (or `python evaluate.py`).
  Change EVAL_SPLIT or MODEL_PATH at the top of this file before running.

Configuration
-------------
  EVAL_SPLIT  : "val"  → evaluate on 2024 validation data  (default)
               "test" → evaluate on 2025 test data
  MODEL_PATH  : BEST_MODEL_PATH  → best checkpoint by val metric  (default)
               FINAL_MODEL_PATH → model after full training
"""

# ── Change these two variables to control what gets evaluated ─────────────────
EVAL_SPLIT = "val"          # "val" or "test"
MODEL_PATH = None           # set below after imports (uses BEST_MODEL_PATH)
# ─────────────────────────────────────────────────────────────────────────────

import sys
import json
import math
from datetime import datetime
from collections import defaultdict
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO

from config import (
    CACHE_DIR, LOGS_DIR, RESULTS_DIR,
    BEST_MODEL_PATH, FINAL_MODEL_PATH,
    INITIAL_BALANCE, DEVICE,
    FTMO_DAILY_DD_LIMIT, FTMO_MAX_DD_LIMIT,
    TRADE_JOURNAL_CSV, EQUITY_CURVE_CSV,
)
from trading_env import TradingEnv

# Resolve MODEL_PATH default after imports
if MODEL_PATH is None:
    MODEL_PATH = BEST_MODEL_PATH


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

SEP  = "═" * 80
SEP2 = "─" * 80
SEP3 = "·" * 80


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if abs(denominator) < 1e-10:
        return default
    return numerator / denominator


def _annualised_sharpe(daily_returns: list[float]) -> float:
    arr = np.array(daily_returns, dtype=float)
    if len(arr) < 2:
        return 0.0
    std = np.std(arr, ddof=1)
    if std < 1e-10:
        return 0.0
    return float(np.mean(arr) / std * math.sqrt(252))


def _annualised_sortino(daily_returns: list[float]) -> float:
    arr = np.array(daily_returns, dtype=float)
    if len(arr) < 2:
        return 0.0
    neg = arr[arr < 0]
    if len(neg) == 0:
        return float("inf")
    down_std = float(np.std(neg, ddof=1))
    if down_std < 1e-10:
        return float("inf")
    return float(np.mean(arr) / down_std * math.sqrt(252))


def _session_label(hour: int) -> str:
    if 0 <= hour < 7:
        return "Asia"
    elif 7 <= hour < 14:
        return "London"
    else:
        return "NY"


def _streak_stats(outcomes: list[bool]) -> dict:
    """
    Given a list of bool (True=win), return longest/average win & loss streaks.
    """
    if not outcomes:
        return {"longest_win": 0, "longest_loss": 0,
                "avg_win_streak": 0.0, "avg_loss_streak": 0.0}

    win_streaks, loss_streaks = [], []
    cur_w, cur_l = 0, 0
    for w in outcomes:
        if w:
            cur_w += 1
            if cur_l:
                loss_streaks.append(cur_l)
                cur_l = 0
        else:
            cur_l += 1
            if cur_w:
                win_streaks.append(cur_w)
                cur_w = 0
    if cur_w:
        win_streaks.append(cur_w)
    if cur_l:
        loss_streaks.append(cur_l)

    return {
        "longest_win": max(win_streaks, default=0),
        "longest_loss": max(loss_streaks, default=0),
        "avg_win_streak": float(np.mean(win_streaks)) if win_streaks else 0.0,
        "avg_loss_streak": float(np.mean(loss_streaks)) if loss_streaks else 0.0,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 — Load data
# ══════════════════════════════════════════════════════════════════════════════

def load_data(split: str) -> dict:
    cache_file = CACHE_DIR / f"{split}_data.npz"
    if not cache_file.exists():
        print(f"[ERROR] Cache file not found: {cache_file}")
        print("        Please run data_loader.py first to generate the cache files.")
        sys.exit(1)

    print(f"[Step 1] Loading {split} data from {cache_file} …")
    data = np.load(cache_file, allow_pickle=True)

    features    = data["features"]
    ohlc        = data["ohlc"]
    atr         = data["atr"]
    timestamps  = data["timestamps"]
    trading_days       = json.loads(data["trading_days"].item())
    monthly_boundaries = json.loads(data["monthly_boundaries"].item())

    date_range = f"{str(timestamps[0])[:10]} → {str(timestamps[-1])[:10]}"
    print(f"         features shape  : {features.shape}")
    print(f"         OHLC shape      : {ohlc.shape}")
    print(f"         trading days    : {len(trading_days)}")
    print(f"         date range      : {date_range}")
    print(f"         monthly groups  : {len(monthly_boundaries)}")

    return dict(
        features=features,
        ohlc=ohlc,
        atr=atr,
        timestamps=timestamps,
        trading_days=trading_days,
        monthly_boundaries=monthly_boundaries,
        date_range=date_range,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 — Load model
# ══════════════════════════════════════════════════════════════════════════════

def load_model(model_path: Path) -> RecurrentPPO:
    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}")
        print("        Please run train.py first to produce a trained model.")
        sys.exit(1)

    print(f"[Step 2] Loading model from {model_path} …")
    model = RecurrentPPO.load(model_path, device=DEVICE)

    total_params = sum(p.numel() for p in model.policy.parameters())
    print(f"         total parameters: {total_params:,}")
    print(f"         policy class    : {model.policy.__class__.__name__}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Step 4 — Evaluation loop
# ══════════════════════════════════════════════════════════════════════════════

def run_evaluation(model: RecurrentPPO, data: dict, split: str) -> tuple:
    """
    Iterate through every trading day sequentially (deterministic).

    Returns
    -------
    day_records : list[dict]   — one dict per trading day
    all_trades  : list[dict]   — one dict per closed trade
    """

    print(f"[Step 3/4] Creating environment and running evaluation …")

    env_inner = TradingEnv(
        features=data["features"],
        ohlc=data["ohlc"],
        atr=data["atr"],
        timestamps=data["timestamps"],
        trading_days=data["trading_days"],
        monthly_boundaries=data["monthly_boundaries"],
        mode=split,
    )
    env = DummyVecEnv([lambda: env_inner])

    n_days     = len(data["trading_days"])
    day_records: list[dict] = []
    all_trades: list[dict]  = []

    for day_i in range(n_days):
        obs = env.reset()
        lstm_states   = None
        episode_starts = np.array([True])

        # Get the day date from the first bar of this episode (Bug 4 fix)
        first_bar_idx = env_inner.current_step
        if first_bar_idx < len(data["timestamps"]):
            day_date = str(data["timestamps"][first_bar_idx])[:10]
        else:
            day_date = ""

        start_equity  = env_inner.equity
        max_intraday_equity  = start_equity
        min_intraday_equity  = start_equity
        step_infos: list[dict] = []
        action_counts = defaultdict(int)

        # Track the actual entry step when a trade opens (Bug 2 fix)
        _open_trade_entry_step = None

        done = np.array([False])
        while not done[0]:
            # Capture position before step to detect new trade opens (Bug 2 fix)
            pre_position = env_inner.position

            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True,
            )
            episode_starts = np.array([False])

            obs, rewards, done, infos = env.step(action)
            info = infos[0]
            step_infos.append(info)
            action_counts[int(action[0])] += 1

            # Detect new trade opened: position changed from 0 to ±1 (Bug 2 fix)
            if pre_position == 0 and env_inner.position != 0:
                _open_trade_entry_step = env_inner.entry_step

            # Track intraday equity range
            cur_eq = float(info["equity"])
            max_intraday_equity = max(max_intraday_equity, cur_eq)
            min_intraday_equity = min(min_intraday_equity, cur_eq)

            # Collect closed trades
            if info.get("trade_closed"):
                # Use the actual entry step to determine the entry hour (Bug 2 fix)
                if _open_trade_entry_step is not None and _open_trade_entry_step < len(data["timestamps"]):
                    entry_ts_str = str(data["timestamps"][_open_trade_entry_step])
                    try:
                        entry_hour = int(entry_ts_str[11:13])
                    except Exception:
                        entry_hour = 0
                else:
                    entry_hour = 0

                all_trades.append({
                    "date":        day_date,
                    "direction":   int(info["trade_direction"]),
                    "pnl":         float(info["trade_pnl"]),
                    "r_multiple":  float(info["trade_r_multiple"]),
                    "duration_bars": int(info["trade_duration"]),
                    "stop_loss_hit": bool(info["stop_loss_hit"]),
                    "forced_close":  bool(info["forced_close"]),
                    "entry_hour":  entry_hour,
                })
                _open_trade_entry_step = None  # Reset for next trade

        end_equity  = float(step_infos[-1]["equity"]) if step_infos else start_equity
        daily_pnl   = end_equity - start_equity
        daily_pnl_pct = _safe_div(daily_pnl, start_equity) * 100.0
        n_trades    = int(step_infos[-1]["trades_today"]) if step_infos else 0
        max_dd_day  = _safe_div(start_equity - min_intraday_equity, start_equity)

        day_records.append({
            "date":        day_date,
            "start_equity": start_equity,
            "end_equity":   end_equity,
            "daily_pnl":    daily_pnl,
            "daily_pnl_pct": daily_pnl_pct,
            "n_trades":     n_trades,
            "max_dd":       max_dd_day,
            "action_counts": dict(action_counts),
        })

        if (day_i + 1) % 50 == 0 or day_i == n_days - 1:
            print(f"         Day {day_i+1:>3}/{n_days}  {day_date}  "
                  f"equity={end_equity:>10.2f}  trades={n_trades}")

    print(f"         Evaluation complete: {n_days} days, {len(all_trades)} trades.")
    return day_records, all_trades


# ══════════════════════════════════════════════════════════════════════════════
# Step 5 — Compute aggregate metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(
    day_records: list[dict],
    all_trades: list[dict],
    monthly_boundaries: list[dict],
    split: str,
) -> dict:
    m: dict = {}

    # ── Overall ──────────────────────────────────────────────────────────────
    m["n_days"]   = len(day_records)
    m["n_months"] = len(monthly_boundaries)

    # Build month key → list of day_records
    month_days: dict[tuple, list[dict]] = defaultdict(list)
    for mb in monthly_boundaries:
        key = (mb["year"], mb["month"])
        for di in mb["day_indices"]:
            if di < len(day_records):
                month_days[key].append(day_records[di])

    # Monthly P&L: each month ends with final day's end_equity;
    # because equity resets to INITIAL_BALANCE at the start of each month,
    # the month P&L = end_equity_of_last_day_in_month - INITIAL_BALANCE
    monthly_pnl = []
    monthly_returns = []
    month_details: list[dict] = []

    for key in sorted(month_days.keys()):
        days = month_days[key]
        if not days:
            continue
        first_day = days[0]
        last_day  = days[-1]
        month_pnl = last_day["end_equity"] - INITIAL_BALANCE
        month_ret = _safe_div(month_pnl, INITIAL_BALANCE) * 100.0
        monthly_pnl.append(month_pnl)
        monthly_returns.append(month_ret)

        # Running drawdown within month
        running_peak = INITIAL_BALANCE
        max_running_dd = 0.0
        for d in days:
            running_peak = max(running_peak, d["end_equity"])
            dd = _safe_div(running_peak - d["end_equity"], running_peak)
            max_running_dd = max(max_running_dd, dd)

        max_daily_dd = max((d["max_dd"] for d in days), default=0.0)

        # Month trades
        month_trades = [t for t in all_trades if t["date"][:7] == f"{key[0]:04d}-{key[1]:02d}"]
        mt_wins   = [t for t in month_trades if t["pnl"] > 0]
        mt_win_rt = _safe_div(len(mt_wins), len(month_trades)) * 100.0

        # Month Sharpe
        month_daily_rets = [d["daily_pnl_pct"] / 100.0 for d in days]
        mth_sharpe = _annualised_sharpe(month_daily_rets)

        month_details.append({
            "year": key[0], "month": key[1],
            "start_equity": first_day["start_equity"],
            "end_equity":   last_day["end_equity"],
            "pnl":          month_pnl,
            "return_pct":   month_ret,
            "n_trades":     len(month_trades),
            "win_rate":     mt_win_rt,
            "max_daily_dd": max_daily_dd * 100.0,
            "max_running_dd": max_running_dd * 100.0,
            "sharpe":       mth_sharpe,
        })

    m["total_pnl"]       = sum(monthly_pnl)
    m["avg_monthly_ret"] = float(np.mean(monthly_returns)) if monthly_returns else 0.0
    m["month_details"]   = month_details

    # ── Daily returns for Sharpe / Sortino ───────────────────────────────────
    daily_returns = []
    for d in day_records:
        ret = _safe_div(d["daily_pnl"], d["start_equity"])
        daily_returns.append(ret)

    m["sharpe"]  = _annualised_sharpe(daily_returns)
    m["sortino"] = _annualised_sortino(daily_returns)

    # Calmar: annualised_return / max_drawdown
    annualised_ret = m["avg_monthly_ret"] / 100.0 * 12.0
    # Max running drawdown across all months
    global_peak = INITIAL_BALANCE
    global_max_dd = 0.0
    for d in day_records:
        global_peak = max(global_peak, d["end_equity"])
        dd = _safe_div(global_peak - d["end_equity"], global_peak)
        global_max_dd = max(global_max_dd, dd)
    m["max_running_dd"] = global_max_dd * 100.0
    m["calmar"] = _safe_div(annualised_ret, global_max_dd)

    # ── Drawdown analysis ─────────────────────────────────────────────────────
    daily_dds = [d["max_dd"] * 100.0 for d in day_records]
    m["max_daily_dd"]     = max(daily_dds, default=0.0)
    m["avg_daily_dd"]     = float(np.mean(daily_dds)) if daily_dds else 0.0
    m["days_gt_2pct_dd"]  = sum(1 for x in daily_dds if x > 2.0)
    m["days_gt_5pct_dd"]  = sum(1 for x in daily_dds if x > 5.0)

    # FTMO compliance per day and per month
    ftmo_daily_breach_dates = [
        d["date"] for d in day_records if d["max_dd"] > FTMO_DAILY_DD_LIMIT
    ]
    ftmo_monthly_breach_months = []
    for md in month_details:
        if md["max_running_dd"] > FTMO_MAX_DD_LIMIT * 100.0:
            ftmo_monthly_breach_months.append(f"{md['year']}-{md['month']:02d}")

    m["ftmo_daily_breach_dates"]   = ftmo_daily_breach_dates
    m["ftmo_monthly_breach_months"] = ftmo_monthly_breach_months

    # FTMO challenge check
    profit_target_pct = 10.0
    min_trading_days  = 4
    ftmo_profit_ok    = m["avg_monthly_ret"] >= profit_target_pct
    ftmo_daily_dd_ok  = len(ftmo_daily_breach_dates) == 0
    ftmo_total_dd_ok  = len(ftmo_monthly_breach_months) == 0
    ftmo_min_days_ok  = all(
        len(month_days[k]) >= min_trading_days
        for k in month_days
        if month_days[k]
    )
    m["ftmo_passed"] = ftmo_profit_ok and ftmo_daily_dd_ok and ftmo_total_dd_ok and ftmo_min_days_ok
    m["ftmo_profit_ok"]   = ftmo_profit_ok
    m["ftmo_daily_dd_ok"] = ftmo_daily_dd_ok
    m["ftmo_total_dd_ok"] = ftmo_total_dd_ok
    m["ftmo_min_days_ok"] = ftmo_min_days_ok

    # ── Trade statistics ──────────────────────────────────────────────────────
    m["total_trades"] = len(all_trades)
    if all_trades:
        winners  = [t for t in all_trades if t["pnl"] > 0]
        losers   = [t for t in all_trades if t["pnl"] <= 0]
        m["win_rate"]     = _safe_div(len(winners), len(all_trades)) * 100.0
        m["avg_winner"]   = float(np.mean([t["pnl"] for t in winners])) if winners else 0.0
        m["avg_loser"]    = float(np.mean([t["pnl"] for t in losers]))  if losers  else 0.0
        sum_win = sum(t["pnl"] for t in winners)
        sum_los = abs(sum(t["pnl"] for t in losers))
        m["profit_factor"]  = _safe_div(sum_win, sum_los, default=float("inf"))
        r_mults = [t["r_multiple"] for t in all_trades]
        m["avg_r"]          = float(np.mean(r_mults))
        m["median_r"]       = float(np.median(r_mults))
        m["best_trade_r"]   = max(r_mults)
        m["worst_trade_r"]  = min(r_mults)
        durations = [t["duration_bars"] for t in all_trades]
        m["avg_duration"]    = float(np.mean(durations))
        m["median_duration"] = float(np.median(durations))

        # Trade distribution by day
        trades_per_day_counts = defaultdict(int)
        for d in day_records:
            cnt = d["n_trades"]
            bucket = cnt if cnt <= 10 else 11
            trades_per_day_counts[bucket] += 1
        m["trades_per_day_dist"] = dict(trades_per_day_counts)
        m["avg_trades_per_day"]  = _safe_div(len(all_trades), len(day_records))

        # Long vs Short
        longs  = [t for t in all_trades if t["direction"] ==  1]
        shorts = [t for t in all_trades if t["direction"] == -1]
        def dir_stats(trades):
            if not trades:
                return {"count": 0, "win_rate": 0.0, "avg_pnl": 0.0}
            wins = [t for t in trades if t["pnl"] > 0]
            return {
                "count":    len(trades),
                "win_rate": _safe_div(len(wins), len(trades)) * 100.0,
                "avg_pnl":  float(np.mean([t["pnl"] for t in trades])),
            }
        m["long_stats"]  = dir_stats(longs)
        m["short_stats"] = dir_stats(shorts)

        # By session
        session_groups: dict[str, list] = defaultdict(list)
        for t in all_trades:
            session_groups[_session_label(t["entry_hour"])].append(t)
        session_stats = {}
        for sess, trades in session_groups.items():
            session_stats[sess] = dir_stats(trades)
        m["session_stats"] = session_stats

        # Streak analysis
        outcomes = [t["pnl"] > 0 for t in all_trades]
        m["streaks"] = _streak_stats(outcomes)

    else:
        m["win_rate"] = 0.0
        m["avg_winner"] = m["avg_loser"] = 0.0
        m["profit_factor"] = 0.0
        m["avg_r"] = m["median_r"] = 0.0
        m["best_trade_r"] = m["worst_trade_r"] = 0.0
        m["avg_duration"] = m["median_duration"] = 0.0
        m["trades_per_day_dist"] = {}
        m["avg_trades_per_day"]  = 0.0
        m["long_stats"]  = {"count": 0, "win_rate": 0.0, "avg_pnl": 0.0}
        m["short_stats"] = {"count": 0, "win_rate": 0.0, "avg_pnl": 0.0}
        m["session_stats"] = {}
        m["streaks"] = {"longest_win": 0, "longest_loss": 0,
                        "avg_win_streak": 0.0, "avg_loss_streak": 0.0}

    # ── Temporal analysis ─────────────────────────────────────────────────────
    dow_pnl: dict[int, list] = defaultdict(list)
    for d in day_records:
        try:
            dt  = datetime.strptime(d["date"], "%Y-%m-%d")
            dow = dt.weekday()
        except Exception:
            continue
        dow_pnl[dow].append(d["daily_pnl"])
    dow_names = {0: "Monday", 1: "Tuesday", 2: "Wednesday",
                 3: "Thursday", 4: "Friday"}
    m["pnl_by_dow"] = {
        dow_names[dow]: {"avg_pnl": float(np.mean(pnls)), "n_days": len(pnls)}
        for dow, pnls in dow_pnl.items() if pnls
    }

    # P&L and win rate by hour (from trades)
    hour_pnl:  dict[int, list] = defaultdict(list)
    hour_wins: dict[int, list] = defaultdict(list)
    for t in all_trades:
        h = t["entry_hour"]
        hour_pnl[h].append(t["pnl"])
        hour_wins[h].append(1 if t["pnl"] > 0 else 0)
    m["pnl_by_hour"] = {
        h: {
            "avg_pnl":  float(np.mean(hour_pnl[h])),
            "win_rate": _safe_div(sum(hour_wins[h]), len(hour_wins[h])) * 100.0,
            "n_trades": len(hour_pnl[h]),
        }
        for h in sorted(hour_pnl.keys())
    }

    return m


# ══════════════════════════════════════════════════════════════════════════════
# Step 7 — Write report
# ══════════════════════════════════════════════════════════════════════════════

def write_report(
    metrics: dict,
    day_records: list[dict],
    all_trades: list[dict],
    split: str,
    model_path: Path,
    date_range: str,
) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    add = lines.append

    def header(title: str) -> None:
        add("")
        add(SEP)
        add(f"  {title}")
        add(SEP)

    def subheader(title: str) -> None:
        add("")
        add(SEP2)
        add(f"  {title}")
        add(SEP2)

    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Title ─────────────────────────────────────────────────────────────────
    add(SEP)
    add("  RL TRADING AGENT — EVALUATION REPORT")
    add(f"  Generated : {run_ts}")
    add(f"  Split     : {split.upper()}  ({date_range})")
    add(f"  Model     : {model_path}")
    add(SEP)

    # ── Overall Performance ───────────────────────────────────────────────────
    header("OVERALL PERFORMANCE")
    add(f"  Trading days          : {metrics['n_days']}")
    add(f"  Months evaluated      : {metrics['n_months']}")
    add(f"  Total P&L             : ${metrics['total_pnl']:>10.2f}")
    add(f"  Avg monthly return    : {metrics['avg_monthly_ret']:>8.2f}%")
    add(f"  Total trades          : {metrics['total_trades']}")
    add(f"  Avg trades / day      : {metrics['avg_trades_per_day']:.2f}")

    # ── Risk-Adjusted Metrics ─────────────────────────────────────────────────
    header("RISK-ADJUSTED METRICS")
    sortino_str = f"{metrics['sortino']:.4f}" if math.isfinite(metrics['sortino']) else "inf"
    add(f"  Sharpe Ratio (ann.)   : {metrics['sharpe']:>8.4f}")
    add(f"  Sortino Ratio (ann.)  : {sortino_str:>8}")
    add(f"  Calmar Ratio          : {metrics['calmar']:>8.4f}")
    add(f"  Max running drawdown  : {metrics['max_running_dd']:>7.2f}%")

    # ── Drawdown Analysis ─────────────────────────────────────────────────────
    header("DRAWDOWN ANALYSIS")
    add(f"  Max single-day DD     : {metrics['max_daily_dd']:>7.2f}%")
    add(f"  Avg daily DD          : {metrics['avg_daily_dd']:>7.2f}%")
    add(f"  Max running DD        : {metrics['max_running_dd']:>7.2f}%")
    add(f"  Days > 2% daily DD    : {metrics['days_gt_2pct_dd']}")
    add(f"  Days > 5% daily DD    : {metrics['days_gt_5pct_dd']}  (FTMO single-day breach)")

    # ── Trade Statistics ──────────────────────────────────────────────────────
    header("TRADE STATISTICS")
    add(f"  Total trades          : {metrics['total_trades']}")
    add(f"  Win rate              : {metrics['win_rate']:>7.2f}%")
    add(f"  Average winner        : ${metrics['avg_winner']:>10.2f}")
    add(f"  Average loser         : ${metrics['avg_loser']:>10.2f}")
    add(f"  Profit factor         : {metrics['profit_factor']:>8.4f}")
    add(f"  Average R-multiple    : {metrics['avg_r']:>8.4f}")
    add(f"  Median R-multiple     : {metrics['median_r']:>8.4f}")
    add(f"  Best trade  (R)       : {metrics['best_trade_r']:>8.4f}")
    add(f"  Worst trade (R)       : {metrics['worst_trade_r']:>8.4f}")
    add(f"  Avg trade duration    : {metrics['avg_duration']:>7.1f} bars")
    add(f"  Median trade duration : {metrics['median_duration']:>7.1f} bars")

    # ── Trade Distribution ────────────────────────────────────────────────────
    header("TRADE DISTRIBUTION")

    subheader("Trades per day")
    dist = metrics["trades_per_day_dist"]
    for bucket in sorted(dist.keys()):
        label = f"{bucket}" if bucket <= 10 else ">10"
        add(f"    {label:>3} trades/day : {dist[bucket]} days")

    subheader("Long vs Short")
    for label, stats in [("Long", metrics["long_stats"]), ("Short", metrics["short_stats"])]:
        add(f"    {label:<6}  count={stats['count']:>4}  "
            f"win_rate={stats['win_rate']:>6.2f}%  "
            f"avg_pnl=${stats['avg_pnl']:>8.2f}")

    subheader("By Session")
    for sess in ["Asia", "London", "NY"]:
        stats = metrics["session_stats"].get(sess, {"count": 0, "win_rate": 0.0, "avg_pnl": 0.0})
        add(f"    {sess:<8}  count={stats['count']:>4}  "
            f"win_rate={stats['win_rate']:>6.2f}%  "
            f"avg_pnl=${stats['avg_pnl']:>8.2f}")

    # ── Monthly Breakdown ─────────────────────────────────────────────────────
    header("MONTHLY BREAKDOWN")
    col_hdr = (f"  {'Month':<10} {'StartEq':>10} {'EndEq':>10} "
               f"{'P&L':>10} {'Ret%':>7} {'Trades':>7} "
               f"{'WinRate':>8} {'MaxDayDD':>9} {'MaxRunDD':>9} {'Sharpe':>8}")
    add(col_hdr)
    add("  " + "─" * (len(col_hdr) - 2))
    for md in metrics["month_details"]:
        add(f"  {md['year']}-{md['month']:02d}    "
            f"{md['start_equity']:>10.2f} {md['end_equity']:>10.2f} "
            f"{md['pnl']:>10.2f} {md['return_pct']:>6.2f}% "
            f"{md['n_trades']:>7} "
            f"{md['win_rate']:>7.2f}% "
            f"{md['max_daily_dd']:>8.2f}% "
            f"{md['max_running_dd']:>8.2f}% "
            f"{md['sharpe']:>8.4f}")

    # ── Streak Analysis ───────────────────────────────────────────────────────
    header("STREAK ANALYSIS")
    st = metrics["streaks"]
    add(f"  Longest winning streak  : {st['longest_win']}")
    add(f"  Longest losing streak   : {st['longest_loss']}")
    add(f"  Avg winning streak len  : {st['avg_win_streak']:.2f}")
    add(f"  Avg losing streak len   : {st['avg_loss_streak']:.2f}")

    # ── Temporal Analysis ─────────────────────────────────────────────────────
    header("TEMPORAL ANALYSIS")

    subheader("P&L by Day of Week")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    for day_name in day_order:
        if day_name in metrics["pnl_by_dow"]:
            info_d = metrics["pnl_by_dow"][day_name]
            add(f"    {day_name:<12}  avg_pnl=${info_d['avg_pnl']:>8.2f}  "
                f"n_days={info_d['n_days']}")

    subheader("P&L and Win Rate by Entry Hour")
    add(f"    {'Hour':>5}  {'n_trades':>9}  {'avg_pnl':>10}  {'win_rate':>9}")
    for h, info_h in metrics["pnl_by_hour"].items():
        add(f"    {h:>5}  {info_h['n_trades']:>9}  "
            f"${info_h['avg_pnl']:>9.2f}  "
            f"{info_h['win_rate']:>8.2f}%")

    # ── FTMO Compliance ───────────────────────────────────────────────────────
    header("FTMO COMPLIANCE CHECK")
    result = "PASSED ✓" if metrics["ftmo_passed"] else "FAILED ✗"
    add(f"  Overall result        : {result}")
    add("")
    add(f"  10% profit target     : {'PASS' if metrics['ftmo_profit_ok']   else 'FAIL'}  "
        f"(avg monthly return = {metrics['avg_monthly_ret']:.2f}%,  target ≥ 10.00%)")
    add(f"  5% daily DD limit     : {'PASS' if metrics['ftmo_daily_dd_ok'] else 'FAIL'}  "
        f"({len(metrics['ftmo_daily_breach_dates'])} breach days)")
    add(f"  10% total DD limit    : {'PASS' if metrics['ftmo_total_dd_ok'] else 'FAIL'}  "
        f"({len(metrics['ftmo_monthly_breach_months'])} breach months)")
    add(f"  Min 4 trading days/mo : {'PASS' if metrics['ftmo_min_days_ok'] else 'FAIL'}")

    if metrics["ftmo_daily_breach_dates"]:
        add("")
        add("  Days breaching 5% daily DD limit:")
        for date_str in metrics["ftmo_daily_breach_dates"]:
            d_rec = next((d for d in day_records if d["date"] == date_str), None)
            if d_rec:
                add(f"    {date_str}  max_dd={d_rec['max_dd']*100:.2f}%")
            else:
                add(f"    {date_str}")

    if metrics["ftmo_monthly_breach_months"]:
        add("")
        add("  Months breaching 10% total DD limit:")
        for month_str in metrics["ftmo_monthly_breach_months"]:
            add(f"    {month_str}")

    # ── Executive Summary ─────────────────────────────────────────────────────
    header("EXECUTIVE SUMMARY")
    verdict  = "passed" if metrics["ftmo_passed"] else "failed"
    sortino_exec = f"{metrics['sortino']:.4f}" if math.isfinite(metrics['sortino']) else "inf"
    summary = (
        f"  The agent {verdict} FTMO compliance. Over {metrics['n_months']} months of "
        f"{split} data, it achieved {metrics['avg_monthly_ret']:.2f}% average monthly "
        f"return with a Sharpe ratio of {metrics['sharpe']:.4f}, maximum drawdown of "
        f"{metrics['max_running_dd']:.2f}%, and a win rate of {metrics['win_rate']:.2f}%. "
        f"It averaged {metrics['avg_trades_per_day']:.2f} trades per day with an average "
        f"R-multiple of {metrics['avg_r']:.4f}."
    )
    add(summary)
    add("")
    add(SEP)
    add("")

    report_text = "\n".join(lines)

    # ── Write to file ─────────────────────────────────────────────────────────
    with open(LOGS_DIR / "evaluation_log.txt", "w", encoding="utf-8") as fh:
        fh.write(report_text)

    # Also print to console
    print(report_text)

    # ── Save trade journal CSV ────────────────────────────────────────────────
    if all_trades:
        import csv
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(TRADE_JOURNAL_CSV, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=all_trades[0].keys())
            writer.writeheader()
            writer.writerows(all_trades)
        print(f"[Info] Trade journal written to: {TRADE_JOURNAL_CSV}")

    # ── Save equity curve CSV ─────────────────────────────────────────────────
    import csv
    with open(EQUITY_CURVE_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "start_equity", "end_equity", "daily_pnl",
                         "daily_pnl_pct", "n_trades", "max_dd_pct"])
        for d in day_records:
            writer.writerow([
                d["date"], f"{d['start_equity']:.2f}", f"{d['end_equity']:.2f}",
                f"{d['daily_pnl']:.2f}", f"{d['daily_pnl_pct']:.4f}",
                d["n_trades"], f"{d['max_dd']*100:.4f}",
            ])
    print(f"[Info] Equity curve written to  : {EQUITY_CURVE_CSV}")
    print(f"[Info] Evaluation log written to: {LOGS_DIR / 'evaluation_log.txt'}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print(SEP)
    print(f"  RL TRADING AGENT — EVALUATE.PY")
    print(f"  Split: {EVAL_SPLIT.upper()}    Model: {MODEL_PATH}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEP)

    # Step 1 — data
    data = load_data(EVAL_SPLIT)

    # Step 2 — model
    model = load_model(MODEL_PATH)

    # Steps 3 & 4 — environment + evaluation loop
    day_records, all_trades = run_evaluation(model, data, EVAL_SPLIT)

    # Step 5 — metrics
    print("[Step 5] Computing metrics …")
    metrics = compute_metrics(
        day_records, all_trades, data["monthly_boundaries"], EVAL_SPLIT
    )

    # Steps 6 & 7 — FTMO check + report
    print("[Step 6/7] Writing report …")
    write_report(
        metrics, day_records, all_trades,
        split=EVAL_SPLIT,
        model_path=MODEL_PATH,
        date_range=data["date_range"],
    )

    print(SEP)
    print("  evaluate.py COMPLETE.")
    print(SEP)


if __name__ == "__main__":
    main()