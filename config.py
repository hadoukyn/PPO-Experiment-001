"""
config.py — Central Configuration Module
=========================================
Single source of truth for every path, constant, hyperparameter, and feature
definition used across the entire RL trading pipeline.

No computation logic. No model logic. Only constants, paths, and parameter definitions.
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

# ═══════════════════════════════════════════════════════════════════════════════
# PATH DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

BASE_DIR: Path          = Path("C:\\Users\\Administrator\\Desktop\\RL Agent")
DATA_DIR: Path          = BASE_DIR / "data"
TRAINING_DIR: Path      = BASE_DIR / "training"
LOGS_DIR: Path          = TRAINING_DIR / "logs"
MODELS_DIR: Path        = TRAINING_DIR / "models"
CHECKPOINTS_DIR: Path   = MODELS_DIR / "checkpoints"
RESULTS_DIR: Path       = TRAINING_DIR / "results"
TB_LOG_DIR: Path        = TRAINING_DIR / "tb_logs"
CACHE_DIR: Path         = DATA_DIR / "preprocessed_cache"

# Input files
INPUT_PARQUET: Path     = DATA_DIR / "US100_RL_features.parquet"   # Raw feature data
SPLIT_METADATA: Path    = DATA_DIR / "split_metadata.json"          # Train/val/test split info

# Model outputs
BEST_MODEL_PATH: Path   = MODELS_DIR / "best_model.zip"             # Best checkpoint by val metric
FINAL_MODEL_PATH: Path  = MODELS_DIR / "final_model.zip"            # Model after full training

# Log files
DATA_LOADER_LOG: Path   = LOGS_DIR / "data_loader_log.txt"          # Data loading diagnostics
TRAINING_LOG: Path      = LOGS_DIR / "training_log.txt"             # Training progress log
EVALUATION_LOG: Path    = LOGS_DIR / "evaluation_log.txt"           # Evaluation metrics log
BACKTEST_LOG: Path      = LOGS_DIR / "backtest_log.txt"             # Backtest diagnostics

# Results files
TRADE_JOURNAL_CSV: Path = RESULTS_DIR / "trade_journal.csv"         # Per-trade record
EQUITY_CURVE_CSV: Path  = RESULTS_DIR / "equity_curve.csv"          # Equity over time
BACKTEST_REPORT: Path   = RESULTS_DIR / "backtest_report.txt"       # Summary backtest report

# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

# 27 market features fed directly into the agent's observation vector
ALL_FEATURE_COLUMNS: list[str] = [
    "ATR_norm",             # ATR normalised by price (volatility proxy)
    "dist_sma_20",          # Distance to 20-bar SMA (mean reversion signal)
    "dist_sma_100",         # Distance to 100-bar SMA (trend signal)
    "dist_ema_9",           # Distance to 9-bar EMA (short momentum)
    "dist_ema_21",          # Distance to 21-bar EMA (medium momentum)
    "momentum_10_norm",     # 10-bar momentum, normalised
    "roc_5",                # 5-bar rate of change
    "rsi_scaled",           # RSI scaled to [-1, 1]
    "macd_norm",            # MACD line normalised
    "macd_signal_norm",     # MACD signal line normalised
    "log_return",           # Log return of current bar
    "rolling_std_20",       # 20-bar rolling standard deviation
    "z_score",              # Z-score of close vs rolling mean
    "candle_body_ratio",    # Body / total range (0–1)
    "candle_range_ratio",   # Candle range / ATR (volatility-adjusted size)
    "close_position_ratio", # Close position within bar's high-low range
    "return_quantile_15",   # Return quantile rank over last 15 bars
    "time_sin",             # Sine encoding of time-of-day
    "time_cos",             # Cosine encoding of time-of-day
    "session_asia",         # Binary flag: Asian session active
    "session_london",       # Binary flag: London session active
    "session_ny",           # Binary flag: New York session active
    "session_progress_sin", # Sine encoding of progress through current session
    "session_progress_cos", # Cosine encoding of progress through current session
    "dist_to_hh_60",        # Distance to 60-bar highest high (support/resistance)
    "dist_to_ll_60",        # Distance to 60-bar lowest low (support/resistance)
    "regime_vol_score",     # Composite volatility regime score
]

# Features present in the parquet but intentionally excluded from observations
EXCLUDED_FROM_OBS: list[str] = [
    "ATR_14",           # Used only for stop-loss sizing; not observed by agent
    "delta_range_norm", # Perfect duplicate of candle_range_ratio (|r|=1.0); dropped
]

OHLC_COLUMNS: list[str]     = ["Open", "High", "Low", "Close"]   # Price bar columns
TIMESTAMP_COLUMN: str       = "Timestamp"                          # Bar datetime index column
ATR_COLUMN: str             = "ATR_14"                             # Kept for SL calc, not in obs

# Observation vector dimensions
# 27 market features (ALL_FEATURE_COLUMNS) + 6 position/account state features
OBSERVATION_DIM: int = 33

# Position state features appended to observation (6 dims):
# [0] position_direction:    -1.0 (short), 0.0 (flat), +1.0 (long)
# [1] unrealized_pnl_norm:   current unrealized PnL / risk_per_trade (R-multiple)
# [2] time_in_position_norm: bars since entry / 1440.0
# [3] daily_pnl_norm:        today's realized+unrealized PnL / initial_balance
# [4] trades_today_norm:     trades taken today / 10.0
# [5] bars_until_eod_norm:   bars remaining until forced close / 1440.0

NUM_ACTIONS: int = 5
# Action space (Discrete(5)):
# 0 = HOLD            — do nothing / stay flat
# 1 = OPEN_LONG       — enter long position (only if currently flat)
# 2 = OPEN_SHORT      — enter short position (only if currently flat)
# 3 = CLOSE_POSITION  — exit current trade (only if in a trade)
# 4 = HOLD_POSITION   — explicitly stay in current trade (only if in a trade)

# ═══════════════════════════════════════════════════════════════════════════════
# TRADING PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

INITIAL_BALANCE: float          = 10_000.0          # Starting account balance in USD
RISK_PER_TRADE_PCT: float       = 0.005             # 0.5% of balance risked per trade
RISK_PER_TRADE: float           = INITIAL_BALANCE * RISK_PER_TRADE_PCT  # = $50.0

SPREAD_PIPS: float              = 1.0               # 1 pip spread applied on entry
PIP_VALUE: float                = 1.0               # 1 pip = 1.0 price unit; 1 pip × 1 lot = $1

ATR_SL_MULTIPLIER: float        = 2.0               # Stop-loss distance = 2 × ATR_14
ATR_SL_FALLBACK_MULTIPLIER: float = 4.0             # Fallback SL if ATR_14 < threshold: 4 × ATR_14
ATR_FALLBACK_THRESHOLD: float   = 1.0               # ATR below this value triggers fallback SL

MIN_LOT_SIZE: float             = 0.01              # Broker minimum lot size
MAX_LOT_SIZE: float             = 10.0              # Hard cap — prevents oversized positions
LOT_STEP: float                 = 0.01              # Broker lot increment step

EPSILON: float                  = 1e-10             # Small constant for division safety

# ═══════════════════════════════════════════════════════════════════════════════
# TRADING HOURS
# ═══════════════════════════════════════════════════════════════════════════════

# Keys: weekday number (0=Monday … 4=Friday)
# Values: (start_hour, start_min, end_hour, end_min, force_close_hour, force_close_min)
TRADING_HOURS: dict[int, tuple[int, int, int, int, int, int]] = {
    0: (1, 5, 23, 50, 23, 45),   # Monday:    01:05 – 23:50, force close 23:45
    1: (1, 5, 23, 50, 23, 45),   # Tuesday:   01:05 – 23:50, force close 23:45
    2: (1, 5, 23, 50, 23, 45),   # Wednesday: 01:05 – 23:50, force close 23:45
    3: (1, 5, 23, 50, 23, 45),   # Thursday:  01:05 – 23:50, force close 23:45
    4: (1, 5, 22, 55, 22, 50),   # Friday:    01:05 – 22:55, force close 22:50
}
# Saturday (5) and Sunday (6) are excluded entirely — no trading.

# ═══════════════════════════════════════════════════════════════════════════════
# DATA SPLIT BOUNDARIES
# ═══════════════════════════════════════════════════════════════════════════════

TRAIN_START: str = "2021-01-01"   # Training data start (inclusive)
TRAIN_END: str   = "2023-12-31"   # Training data end (inclusive)
VAL_START: str   = "2024-01-01"   # Validation data start (inclusive)
VAL_END: str     = "2024-12-31"   # Validation data end (inclusive)
TEST_START: str  = "2025-01-01"   # Test data start (inclusive)
TEST_END: str    = "2025-12-31"   # Test data end (inclusive)

# ═══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

WINSORIZE_LOWER: float = 0.01   # Clip values below the 1st percentile
WINSORIZE_UPPER: float = 0.99   # Clip values above the 99th percentile

# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

MONTHLY_EQUITY_RESET: bool = True   # Reset equity to INITIAL_BALANCE each calendar month

# ═══════════════════════════════════════════════════════════════════════════════
# REWARD PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

# Per-step reward: delta_equity_normalized = price_change * lot_size * direction / RISK_PER_TRADE
# This gives reward in R-multiples, making it scale-invariant.

REWARD_QUALITY_BONUS_THRESHOLD: float  = 1.0    # Begin bonus for trades exceeding 1R
REWARD_QUALITY_BONUS_SCALE: float      = 0.1    # Bonus = 0.1 × max(0, R − 1.0) added at close

REWARD_DRAWDOWN_LAMBDA: float          = 2.0    # Quadratic drawdown penalty scale factor
REWARD_DRAWDOWN_THRESHOLD: float       = 0.02   # Penalty activates above 2% daily drawdown

REWARD_FORCED_CLOSE_PENALTY: float     = -0.1   # Penalty when position force-closed at EOD
REWARD_INVALID_ACTION_PENALTY: float   = -0.001 # Tiny penalty for attempting an invalid action
REWARD_OVERTRADE_PENALTY: float        = -0.01  # Penalty per trade beyond the daily threshold
REWARD_OVERTRADE_THRESHOLD: int        = 10     # Max trades per day before penalty applies

# ═══════════════════════════════════════════════════════════════════════════════
# RECURRENTPPO HYPERPARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

# Tuned for CPU training on Intel i7-6700HQ (4 cores / 8 threads)

PPO_LEARNING_RATE_START: float  = 3e-4      # Initial learning rate
PPO_LEARNING_RATE_END: float    = 1e-5      # Final learning rate (linearly annealed)
PPO_N_STEPS: int                = 512       # Rollout steps per environment per update
PPO_BATCH_SIZE: int             = 128       # Mini-batch size (must divide n_steps × n_envs)
PPO_N_EPOCHS: int               = 5         # Gradient update passes per rollout
PPO_GAMMA: float                = 0.99      # Discount factor for future rewards
PPO_GAE_LAMBDA: float           = 0.95      # GAE lambda for advantage estimation
PPO_CLIP_RANGE: float           = 0.2       # PPO policy clip range (epsilon)
PPO_ENT_COEF_START: float       = 0.01      # Initial entropy coefficient (encourages exploration)
PPO_ENT_COEF_END: float         = 0.001     # Final entropy coefficient (annealed)
PPO_VF_COEF: float              = 0.5       # Value function loss weighting coefficient
PPO_MAX_GRAD_NORM: float        = 0.5       # Maximum gradient norm for clipping

LSTM_HIDDEN_SIZE: int   = 128       # LSTM hidden state size (reduced for CPU efficiency)
LSTM_NUM_LAYERS: int    = 1         # Single LSTM layer (keeps memory footprint manageable)
NET_ARCH: list[int]     = [128, 128] # MLP layer sizes applied after LSTM output

NUM_ENVS: int           = 4             # Parallel environments (1 per physical CPU core)
TOTAL_TIMESTEPS: int    = 5_000_000     # Total environment steps for full training run
DEVICE: str             = "cpu"         # No GPU — GTX 950M not supported by modern PyTorch

EVAL_FREQ: int              = 500_000   # Run validation evaluation every N total steps
CHECKPOINT_FREQ: int        = 250_000   # Save model checkpoint every N total steps
EARLY_STOP_PATIENCE: int    = 5         # Stop training if val metric stagnates for N evals

RANDOM_SEED: int = 42   # Global random seed for reproducibility

# ═══════════════════════════════════════════════════════════════════════════════
# FTMO COMPLIANCE THRESHOLDS  (monitoring / logging only — no trading logic)
# ═══════════════════════════════════════════════════════════════════════════════

FTMO_DAILY_DD_LIMIT: float  = 0.05   # 5% daily drawdown limit (triggers warning)
FTMO_MAX_DD_LIMIT: float    = 0.10   # 10% total account drawdown limit (triggers warning)


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    SEP  = "═" * 70
    SEP2 = "─" * 70

    def check(path: Path) -> str:
        return "✓" if path.exists() else "✗"

    print(SEP)
    print("  RL TRADING AGENT — CONFIGURATION SUMMARY")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEP)

    # ── Paths ──────────────────────────────────────────────────────────────────
    print("\n[PATHS]")
    print(SEP2)
    path_items = [
        ("BASE_DIR",        BASE_DIR),
        ("DATA_DIR",        DATA_DIR),
        ("TRAINING_DIR",    TRAINING_DIR),
        ("LOGS_DIR",        LOGS_DIR),
        ("MODELS_DIR",      MODELS_DIR),
        ("CHECKPOINTS_DIR", CHECKPOINTS_DIR),
        ("RESULTS_DIR",     RESULTS_DIR),
        ("TB_LOG_DIR",      TB_LOG_DIR),
        ("CACHE_DIR",       CACHE_DIR),
    ]
    for name, p in path_items:
        print(f"  {check(p)} {name:<20} {p}")

    print()
    input_files = [
        ("INPUT_PARQUET",   INPUT_PARQUET),
        ("SPLIT_METADATA",  SPLIT_METADATA),
    ]
    for name, p in input_files:
        print(f"  {check(p)} {name:<20} {p}")

    # ── Create output directories ──────────────────────────────────────────────
    print("\n[CREATING OUTPUT DIRECTORIES]")
    print(SEP2)
    output_dirs = [LOGS_DIR, MODELS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, CACHE_DIR, TB_LOG_DIR]
    for d in output_dirs:
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            print(f"  CREATED  {d}")
        else:
            print(f"  EXISTS   {d}")

    # ── Feature definitions ────────────────────────────────────────────────────
    print("\n[FEATURE DEFINITIONS]")
    print(SEP2)
    print(f"  ALL_FEATURE_COLUMNS  ({len(ALL_FEATURE_COLUMNS)} features):")
    for i, f in enumerate(ALL_FEATURE_COLUMNS, 1):
        print(f"    {i:>2}. {f}")
    print(f"\n  EXCLUDED_FROM_OBS ({len(EXCLUDED_FROM_OBS)} features):")
    for f in EXCLUDED_FROM_OBS:
        print(f"    – {f}")
    print(f"\n  OHLC_COLUMNS    : {OHLC_COLUMNS}")
    print(f"  TIMESTAMP_COLUMN: {TIMESTAMP_COLUMN}")
    print(f"  ATR_COLUMN      : {ATR_COLUMN}")

    # ── Observation breakdown ──────────────────────────────────────────────────
    print("\n[OBSERVATION DIMENSION BREAKDOWN]")
    print(SEP2)
    print(f"  Market features (ALL_FEATURE_COLUMNS) : {len(ALL_FEATURE_COLUMNS)}")
    print(f"  Position/account state features       :  6")
    print(f"  ─────────────────────────────────────────")
    print(f"  OBSERVATION_DIM (total)               : {OBSERVATION_DIM}")
    print(f"  NUM_ACTIONS                           : {NUM_ACTIONS}")

    # ── Trading parameters ─────────────────────────────────────────────────────
    print("\n[TRADING PARAMETERS]")
    print(SEP2)
    print(f"  INITIAL_BALANCE            : ${INITIAL_BALANCE:,.2f}")
    print(f"  RISK_PER_TRADE_PCT         : {RISK_PER_TRADE_PCT*100:.2f}%")
    print(f"  RISK_PER_TRADE             : ${RISK_PER_TRADE:.2f}")
    print(f"  SPREAD_PIPS                : {SPREAD_PIPS}")
    print(f"  PIP_VALUE                  : {PIP_VALUE}")
    print(f"  ATR_SL_MULTIPLIER          : {ATR_SL_MULTIPLIER}×")
    print(f"  ATR_SL_FALLBACK_MULTIPLIER : {ATR_SL_FALLBACK_MULTIPLIER}×  (ATR < {ATR_FALLBACK_THRESHOLD})")
    print(f"  LOT SIZE  min/max/step     : {MIN_LOT_SIZE} / {MAX_LOT_SIZE} / {LOT_STEP}")
    print(f"  EPSILON                    : {EPSILON}")

    # ── Trading hours ──────────────────────────────────────────────────────────
    print("\n[TRADING HOURS  (UTC)]")
    print(SEP2)
    day_names = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday"}
    for d, (sh, sm, eh, em, fh, fm) in TRADING_HOURS.items():
        print(f"  {day_names[d]:<10}  {sh:02d}:{sm:02d} – {eh:02d}:{em:02d}   "
              f"force-close {fh:02d}:{fm:02d}")
    print("  Saturday / Sunday — no trading")

    # ── Data splits ────────────────────────────────────────────────────────────
    print("\n[DATA SPLIT BOUNDARIES]")
    print(SEP2)
    print(f"  TRAIN  {TRAIN_START}  →  {TRAIN_END}")
    print(f"  VAL    {VAL_START}  →  {VAL_END}")
    print(f"  TEST   {TEST_START}  →  {TEST_END}")

    # ── Preprocessing ──────────────────────────────────────────────────────────
    print("\n[PREPROCESSING PARAMETERS]")
    print(SEP2)
    print(f"  WINSORIZE_LOWER : {WINSORIZE_LOWER}  (clip below 1st pct)")
    print(f"  WINSORIZE_UPPER : {WINSORIZE_UPPER}  (clip above 99th pct)")

    # ── Environment ────────────────────────────────────────────────────────────
    print("\n[ENVIRONMENT PARAMETERS]")
    print(SEP2)
    print(f"  MONTHLY_EQUITY_RESET : {MONTHLY_EQUITY_RESET}")

    # ── Reward ─────────────────────────────────────────────────────────────────
    print("\n[REWARD PARAMETERS]")
    print(SEP2)
    print(f"  QUALITY_BONUS_THRESHOLD   : {REWARD_QUALITY_BONUS_THRESHOLD}R")
    print(f"  QUALITY_BONUS_SCALE       : {REWARD_QUALITY_BONUS_SCALE}")
    print(f"  DRAWDOWN_LAMBDA           : {REWARD_DRAWDOWN_LAMBDA}")
    print(f"  DRAWDOWN_THRESHOLD        : {REWARD_DRAWDOWN_THRESHOLD*100:.1f}%")
    print(f"  FORCED_CLOSE_PENALTY      : {REWARD_FORCED_CLOSE_PENALTY}")
    print(f"  INVALID_ACTION_PENALTY    : {REWARD_INVALID_ACTION_PENALTY}")
    print(f"  OVERTRADE_PENALTY         : {REWARD_OVERTRADE_PENALTY}  (after {REWARD_OVERTRADE_THRESHOLD} trades/day)")

    # ── RecurrentPPO hyperparameters ───────────────────────────────────────────
    print("\n[RECURRENTPPO HYPERPARAMETERS]")
    print(SEP2)
    print(f"  Learning rate  start → end : {PPO_LEARNING_RATE_START} → {PPO_LEARNING_RATE_END}")
    print(f"  Entropy coef   start → end : {PPO_ENT_COEF_START} → {PPO_ENT_COEF_END}")
    print(f"  n_steps        : {PPO_N_STEPS}")
    print(f"  batch_size     : {PPO_BATCH_SIZE}")
    print(f"  n_epochs       : {PPO_N_EPOCHS}")
    print(f"  gamma          : {PPO_GAMMA}")
    print(f"  gae_lambda     : {PPO_GAE_LAMBDA}")
    print(f"  clip_range     : {PPO_CLIP_RANGE}")
    print(f"  vf_coef        : {PPO_VF_COEF}")
    print(f"  max_grad_norm  : {PPO_MAX_GRAD_NORM}")
    print(f"  LSTM hidden    : {LSTM_HIDDEN_SIZE}  layers: {LSTM_NUM_LAYERS}")
    print(f"  net_arch       : {NET_ARCH}")
    print(f"  NUM_ENVS       : {NUM_ENVS}")
    print(f"  TOTAL_TIMESTEPS: {TOTAL_TIMESTEPS:,}")
    print(f"  EVAL_FREQ      : {EVAL_FREQ:,}")
    print(f"  CHECKPOINT_FREQ: {CHECKPOINT_FREQ:,}")
    print(f"  EARLY_STOP     : patience={EARLY_STOP_PATIENCE} evals")
    print(f"  RANDOM_SEED    : {RANDOM_SEED}")

    # ── FTMO thresholds ────────────────────────────────────────────────────────
    print("\n[FTMO COMPLIANCE THRESHOLDS]")
    print(SEP2)
    print(f"  Daily drawdown limit : {FTMO_DAILY_DD_LIMIT*100:.1f}%")
    print(f"  Max drawdown limit   : {FTMO_MAX_DD_LIMIT*100:.1f}%")

    # ── Hardware note ──────────────────────────────────────────────────────────
    print("\n[HARDWARE]")
    print(SEP2)
    print(f"  Device: CPU (GTX 950M not supported by modern PyTorch)")
    print(f"  DEVICE constant: \"{DEVICE}\"")

    print()
    print(SEP)
    print("  Configuration loaded successfully.")
    print(SEP)
