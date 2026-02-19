"""
train.py — RecurrentPPO Training Script
========================================
Loads preprocessed US100 trading data, creates parallel training environments,
configures and trains a RecurrentPPO (LSTM) agent, performs periodic validation
with Sharpe-based early stopping, and saves checkpoints + best/final models.

Run from VS Code play button or CLI:
    python train.py

If a checkpoint is found, training resumes automatically.
Expected training time: 24–48 hours on CPU (Intel i7-6700HQ).
"""

import os
import sys
import json
import time
import glob
import traceback
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# ── Ensure the training directory is on the path ──────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import (
    # Paths
    CACHE_DIR, CHECKPOINTS_DIR, MODELS_DIR, LOGS_DIR, TB_LOG_DIR,
    BEST_MODEL_PATH, FINAL_MODEL_PATH, TRAINING_LOG,
    # PPO hyperparameters
    PPO_LEARNING_RATE_START, PPO_LEARNING_RATE_END,
    PPO_N_STEPS, PPO_BATCH_SIZE, PPO_N_EPOCHS,
    PPO_GAMMA, PPO_GAE_LAMBDA, PPO_CLIP_RANGE,
    PPO_ENT_COEF_START, PPO_ENT_COEF_END,
    PPO_VF_COEF, PPO_MAX_GRAD_NORM,
    # LSTM architecture
    LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, NET_ARCH,
    # Training control
    NUM_ENVS, TOTAL_TIMESTEPS, DEVICE, RANDOM_SEED,
    EVAL_FREQ, CHECKPOINT_FREQ, EARLY_STOP_PATIENCE,
    # Constants
    EPSILON,
)
from trading_env import TradingEnv

# ── SB3 imports ───────────────────────────────────────────────────────────────
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback


# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def setup_logger(log_path: Path) -> logging.Logger:
    """Create a logger that writes to both console and the training log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("TrainRL")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER: learning rate schedule
# ═══════════════════════════════════════════════════════════════════════════════

def linear_schedule(initial_value: float, final_value: float):
    """Return a callable linear schedule from initial_value to final_value."""
    def func(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * progress_remaining
    return func


# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def make_env(rank, seed, features, ohlc, atr, timestamps, trading_days, monthly_boundaries):
    """Factory function returning a thunk that creates a TradingEnv (train mode)."""
    def _init():
        env = TradingEnv(
            features, ohlc, atr, timestamps, trading_days, monthly_boundaries,
            mode="train",
        )
        env.reset(seed=seed + rank)
        return env
    return _init


# ═══════════════════════════════════════════════════════════════════════════════
# CALLBACK: Entropy Annealing
# ═══════════════════════════════════════════════════════════════════════════════

class EntropyAnnealingCallback(BaseCallback):
    """Linearly anneal ent_coef from PPO_ENT_COEF_START to PPO_ENT_COEF_END."""

    def __init__(self, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps

    def _on_step(self) -> bool:
        progress = min(self.num_timesteps / self.total_timesteps, 1.0)
        new_coef = PPO_ENT_COEF_START + (PPO_ENT_COEF_END - PPO_ENT_COEF_START) * progress
        self.model.ent_coef = new_coef
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# CALLBACK: Progress Logging
# ═══════════════════════════════════════════════════════════════════════════════

class ProgressLoggingCallback(BaseCallback):
    """Log training progress every LOG_INTERVAL steps."""

    LOG_INTERVAL = 10_000

    def __init__(self, total_timesteps: int, logger: logging.Logger, verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.log = logger
        self._start_time = time.time()
        self._last_log_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_log_step < self.LOG_INTERVAL:
            return True
        self._last_log_step = self.num_timesteps

        elapsed = time.time() - self._start_time
        progress = self.num_timesteps / self.total_timesteps
        remaining_steps = self.total_timesteps - self.num_timesteps
        eta_seconds = (elapsed / max(progress, 1e-9)) - elapsed
        eta_str = str(timedelta(seconds=int(eta_seconds)))

        # Try to get monitor stats
        ep_rew_mean = float("nan")
        ep_len_mean = float("nan")
        if hasattr(self.model, "ep_info_buffer") and len(self.model.ep_info_buffer) > 0:
            ep_rew_mean = np.mean([ep["r"] for ep in self.model.ep_info_buffer])
            ep_len_mean = np.mean([ep["l"] for ep in self.model.ep_info_buffer])

        # Current LR (call the schedule)
        current_lr = self.model.lr_schedule(1.0 - progress)
        current_ent = float(self.model.ent_coef)

        self.log.info(
            f"Step {self.num_timesteps:>9,} / {self.total_timesteps:,} "
            f"({progress*100:.1f}%)  ETA: {eta_str}  "
            f"ep_rew={ep_rew_mean:.3f}  ep_len={ep_len_mean:.0f}  "
            f"lr={current_lr:.2e}  ent={current_ent:.4f}"
        )
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# CALLBACK: Validation + Early Stopping
# ═══════════════════════════════════════════════════════════════════════════════

class ValidationCallback(BaseCallback):
    """
    Runs full validation every EVAL_FREQ steps, computes Sharpe ratio and other
    metrics, saves the best model, and implements early stopping.
    """

    def __init__(
        self,
        val_env: VecMonitor,
        val_trading_days: list,
        logger: logging.Logger,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.val_env = val_env
        self.val_trading_days = val_trading_days
        self.log = logger

        self.best_sharpe = -np.inf
        self.best_sharpe_step = 0
        self.no_improvement_count = 0
        self._last_eval_step = 0

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_metrics(daily_pnls: list, trade_pnls: list, trade_rs: list):
        """Return dict of performance metrics from raw P&L lists."""
        daily_arr = np.array(daily_pnls, dtype=np.float64)
        trade_arr = np.array(trade_pnls, dtype=np.float64) if trade_pnls else np.array([0.0])
        r_arr = np.array(trade_rs, dtype=np.float64) if trade_rs else np.array([0.0])

        # Sharpe (annualised, using daily P&L as proxy for daily returns)
        mean_ret = np.mean(daily_arr)
        std_ret = np.std(daily_arr, ddof=1) if len(daily_arr) > 1 else 0.0
        sharpe = mean_ret / (std_ret + EPSILON) * np.sqrt(252)

        # Total return (sum of daily P&Ls)
        total_return = float(np.sum(daily_arr))

        # Max drawdown (on cumulative daily P&L curve)
        cum = np.cumsum(daily_arr)
        running_max = np.maximum.accumulate(cum)
        drawdown = running_max - cum
        max_dd = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

        # Win rate
        wins = np.sum(trade_arr > 0)
        total_trades = len(trade_arr)
        win_rate = float(wins / total_trades) if total_trades > 0 else 0.0

        avg_r = float(np.mean(r_arr)) if len(r_arr) > 0 else 0.0

        return {
            "sharpe": float(sharpe),
            "total_return": total_return,
            "max_drawdown": max_dd,
            "win_rate": win_rate,
            "avg_r_multiple": avg_r,
            "trade_count": total_trades,
            "days_evaluated": len(daily_arr),
        }

    # ── main evaluation ───────────────────────────────────────────────────────

    def _run_validation(self):
        self.log.info("─" * 60)
        self.log.info(f"[VAL] Starting validation at step {self.num_timesteps:,} ...")

        try:
            n_days = len(self.val_trading_days)
            daily_pnls = []
            trade_pnls = []
            trade_rs = []

            obs = self.val_env.reset()
            lstm_states = None
            episode_starts = np.ones((1,), dtype=bool)
            day_count = 0

            while day_count < n_days:
                action, lstm_states = self.model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True,
                )
                obs, reward, done, infos = self.val_env.step(action)
                episode_starts = done  # reset LSTM at episode boundaries

                # Collect per-step trade info
                for info in infos:
                    if info.get("trade_closed", False):
                        trade_pnls.append(info.get("trade_pnl", 0.0))
                        trade_rs.append(info.get("trade_r_multiple", 0.0))

                # Episode done = one trading day finished
                if done[0]:
                    daily_pnl = infos[0].get("daily_pnl", 0.0)
                    daily_pnls.append(daily_pnl)
                    day_count += 1

                    # Reset LSTM state for next episode
                    lstm_states = None

                    if day_count >= n_days:
                        break

            if not daily_pnls:
                self.log.warning("[VAL] No daily P&L data collected — skipping metric computation.")
                return

            metrics = self._compute_metrics(daily_pnls, trade_pnls, trade_rs)
            sharpe = metrics["sharpe"]

            self.log.info(
                f"[VAL] Sharpe={sharpe:.4f}  TotalPnL=${metrics['total_return']:.2f}  "
                f"MaxDD=${metrics['max_drawdown']:.2f}  WinRate={metrics['win_rate']*100:.1f}%  "
                f"AvgR={metrics['avg_r_multiple']:.3f}  Trades={metrics['trade_count']}  "
                f"Days={metrics['days_evaluated']}"
            )

            # ── Save best model ────────────────────────────────────────────────
            if sharpe > self.best_sharpe:
                self.best_sharpe = sharpe
                self.best_sharpe_step = self.num_timesteps
                self.no_improvement_count = 0
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                self.model.save(str(BEST_MODEL_PATH))
                self.log.info(
                    f"[VAL] ✓ New best Sharpe={sharpe:.4f} → saved to {BEST_MODEL_PATH}"
                )
            else:
                self.no_improvement_count += 1
                self.log.info(
                    f"[VAL] No improvement ({self.no_improvement_count}/{EARLY_STOP_PATIENCE}).  "
                    f"Best still {self.best_sharpe:.4f} at step {self.best_sharpe_step:,}."
                )

                # ── Early stopping ─────────────────────────────────────────────
                if self.no_improvement_count >= EARLY_STOP_PATIENCE:
                    self.log.info(
                        f"[VAL] Early stopping triggered after "
                        f"{self.no_improvement_count} evaluations without improvement."
                    )
                    return False  # signal to stop training

        except Exception:
            self.log.error("[VAL] Exception during validation:\n" + traceback.format_exc())

        self.log.info("─" * 60)
        return True

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step < EVAL_FREQ:
            return True
        self._last_eval_step = self.num_timesteps
        result = self._run_validation()
        if result is False:
            return False  # stop training
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # Windows safety

    # ── Ensure output directories exist ───────────────────────────────────────
    for d in [LOGS_DIR, MODELS_DIR, CHECKPOINTS_DIR, TB_LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    log = setup_logger(TRAINING_LOG)
    SEP = "═" * 70

    log.info(SEP)
    log.info("  RL TRADING AGENT — TRAINING START")
    log.info(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(SEP)

    # ── Log hyperparameters ───────────────────────────────────────────────────
    log.info("[CONFIG] Hyperparameters:")
    log.info(f"  TOTAL_TIMESTEPS   = {TOTAL_TIMESTEPS:,}")
    log.info(f"  NUM_ENVS          = {NUM_ENVS}")
    log.info(f"  DEVICE            = {DEVICE}")
    log.info(f"  RANDOM_SEED       = {RANDOM_SEED}")
    log.info(f"  LR start→end      = {PPO_LEARNING_RATE_START} → {PPO_LEARNING_RATE_END}")
    log.info(f"  ENT_COEF start→end= {PPO_ENT_COEF_START} → {PPO_ENT_COEF_END}")
    log.info(f"  N_STEPS           = {PPO_N_STEPS}")
    log.info(f"  BATCH_SIZE        = {PPO_BATCH_SIZE}")
    log.info(f"  N_EPOCHS          = {PPO_N_EPOCHS}")
    log.info(f"  GAMMA             = {PPO_GAMMA}")
    log.info(f"  GAE_LAMBDA        = {PPO_GAE_LAMBDA}")
    log.info(f"  CLIP_RANGE        = {PPO_CLIP_RANGE}")
    log.info(f"  VF_COEF           = {PPO_VF_COEF}")
    log.info(f"  MAX_GRAD_NORM     = {PPO_MAX_GRAD_NORM}")
    log.info(f"  LSTM_HIDDEN_SIZE  = {LSTM_HIDDEN_SIZE}")
    log.info(f"  LSTM_NUM_LAYERS   = {LSTM_NUM_LAYERS}")
    log.info(f"  NET_ARCH          = {NET_ARCH}")
    log.info(f"  EVAL_FREQ         = {EVAL_FREQ:,}")
    log.info(f"  CHECKPOINT_FREQ   = {CHECKPOINT_FREQ:,}")
    log.info(f"  EARLY_STOP_PAT.   = {EARLY_STOP_PATIENCE}")

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 1: Check if training is already complete
    # ═══════════════════════════════════════════════════════════════════════════

    if FINAL_MODEL_PATH.exists():
        log.info(f"[INFO] Final model already exists: {FINAL_MODEL_PATH}")
        answer = input("Training appears complete. Retrain from scratch? [y/N]: ").strip().lower()
        if answer != "y":
            log.info("[INFO] Exiting. Delete or rename final_model.zip to retrain.")
            sys.exit(0)
        log.info("[INFO] User chose to retrain. Continuing...")

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 2: Load preprocessed data
    # ═══════════════════════════════════════════════════════════════════════════

    log.info(SEP)
    log.info("[STEP 1] Loading preprocessed data ...")

    train_npz_path = CACHE_DIR / "train_data.npz"
    val_npz_path   = CACHE_DIR / "val_data.npz"

    for path in (train_npz_path, val_npz_path):
        if not path.exists():
            log.error(f"Cache file not found: {path}")
            log.error("Please run data_loader.py first to generate the cache files.")
            sys.exit(1)

    def load_npz(path: Path):
        data = np.load(path, allow_pickle=True)
        features           = data["features"]
        ohlc               = data["ohlc"]
        atr                = data["atr"]
        timestamps         = data["timestamps"]
        trading_days       = json.loads(data["trading_days"].item())
        monthly_boundaries = json.loads(data["monthly_boundaries"].item())
        return features, ohlc, atr, timestamps, trading_days, monthly_boundaries

    (tr_features, tr_ohlc, tr_atr, tr_ts, tr_days, tr_months) = load_npz(train_npz_path)
    (va_features, va_ohlc, va_atr, va_ts, va_days, va_months) = load_npz(val_npz_path)

    log.info(f"  [TRAIN] features={tr_features.shape}  ohlc={tr_ohlc.shape}  "
             f"trading_days={len(tr_days)}")
    log.info(f"  [VAL]   features={va_features.shape}  ohlc={va_ohlc.shape}  "
             f"trading_days={len(va_days)}")

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 3: Create training environments (SubprocVecEnv)
    # ═══════════════════════════════════════════════════════════════════════════

    log.info(SEP)
    log.info(f"[STEP 2] Creating {NUM_ENVS} parallel training environments ...")

    env_fns = [
        make_env(i, RANDOM_SEED, tr_features, tr_ohlc, tr_atr, tr_ts, tr_days, tr_months)
        for i in range(NUM_ENVS)
    ]
    train_vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    train_vec_env = VecMonitor(train_vec_env)
    log.info(f"  Training env created. Obs space: {train_vec_env.observation_space}")

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 4: Create validation environment (DummyVecEnv)
    # ═══════════════════════════════════════════════════════════════════════════

    log.info("[STEP 3] Creating single validation environment ...")

    val_env = DummyVecEnv([
        lambda: TradingEnv(va_features, va_ohlc, va_atr, va_ts, va_days, va_months, mode="val")
    ])
    val_env = VecMonitor(val_env)
    log.info("  Validation env created.")

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 5: Check for existing checkpoints
    # ═══════════════════════════════════════════════════════════════════════════

    log.info(SEP)
    log.info("[STEP 4] Checking for existing checkpoints ...")

    checkpoint_files = sorted(
        glob.glob(str(CHECKPOINTS_DIR / "checkpoint_*.zip")),
        key=lambda p: int(Path(p).stem.split("_")[1]) if Path(p).stem.split("_")[1].isdigit() else 0,
    )

    resume_checkpoint = None
    if checkpoint_files:
        resume_checkpoint = checkpoint_files[-1]
        log.info(f"  Found {len(checkpoint_files)} checkpoint(s). Latest: {resume_checkpoint}")
    else:
        log.info("  No checkpoints found. Starting fresh training.")

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 6: Configure RecurrentPPO model
    # ═══════════════════════════════════════════════════════════════════════════

    log.info("[STEP 5] Configuring RecurrentPPO model ...")

    policy_kwargs = dict(
        net_arch=NET_ARCH,
        lstm_hidden_size=LSTM_HIDDEN_SIZE,
        n_lstm_layers=LSTM_NUM_LAYERS,
        enable_critic_lstm=True,
        shared_lstm=False,
    )

    if resume_checkpoint is not None:
        log.info(f"  Loading checkpoint: {resume_checkpoint}")
        model = RecurrentPPO.load(
            resume_checkpoint,
            env=train_vec_env,
            device=DEVICE,
            # Override schedules so annealing continues correctly
            custom_objects={
                "learning_rate": linear_schedule(PPO_LEARNING_RATE_START, PPO_LEARNING_RATE_END),
                "clip_range": PPO_CLIP_RANGE,
            },
        )
        steps_done = model.num_timesteps
        remaining_timesteps = max(0, TOTAL_TIMESTEPS - steps_done)
        log.info(f"  Resuming from step {steps_done:,}. Remaining: {remaining_timesteps:,}")
    else:
        model = RecurrentPPO(
            "MlpLstmPolicy",
            train_vec_env,
            learning_rate=linear_schedule(PPO_LEARNING_RATE_START, PPO_LEARNING_RATE_END),
            n_steps=PPO_N_STEPS,
            batch_size=PPO_BATCH_SIZE,
            n_epochs=PPO_N_EPOCHS,
            gamma=PPO_GAMMA,
            gae_lambda=PPO_GAE_LAMBDA,
            clip_range=PPO_CLIP_RANGE,
            ent_coef=PPO_ENT_COEF_START,
            vf_coef=PPO_VF_COEF,
            max_grad_norm=PPO_MAX_GRAD_NORM,
            tensorboard_log=str(TB_LOG_DIR),
            policy_kwargs=policy_kwargs,
            verbose=1,
            seed=RANDOM_SEED,
            device=DEVICE,
        )
        steps_done = 0
        remaining_timesteps = TOTAL_TIMESTEPS
        log.info("  Fresh model created.")

    log.info(f"  Policy: {model.policy}")
    log.info(f"  Total parameters: "
             f"{sum(p.numel() for p in model.policy.parameters()):,}")

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 7: Build callbacks
    # ═══════════════════════════════════════════════════════════════════════════

    log.info("[STEP 6] Building callbacks ...")

    checkpoint_callback = CheckpointCallback(
        save_freq=max(CHECKPOINT_FREQ // NUM_ENVS, 1),  # SB3 counts per-env steps
        save_path=str(CHECKPOINTS_DIR),
        name_prefix="checkpoint",
        verbose=1,
    )

    validation_callback = ValidationCallback(
        val_env=val_env,
        val_trading_days=va_days,
        logger=log,
        verbose=0,
    )

    entropy_callback = EntropyAnnealingCallback(
        total_timesteps=TOTAL_TIMESTEPS,
        verbose=0,
    )

    progress_callback = ProgressLoggingCallback(
        total_timesteps=TOTAL_TIMESTEPS,
        logger=log,
        verbose=0,
    )

    callbacks = CallbackList([
        checkpoint_callback,
        validation_callback,
        entropy_callback,
        progress_callback,
    ])

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 8: Train
    # ═══════════════════════════════════════════════════════════════════════════

    log.info(SEP)
    log.info(f"[STEP 7] Beginning training — {remaining_timesteps:,} steps to go ...")
    log.info(f"  Device : {DEVICE}")
    log.info(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(SEP)

    train_start_time = time.time()

    try:
        model.learn(
            total_timesteps=remaining_timesteps,
            callback=callbacks,
            progress_bar=False,
            reset_num_timesteps=False,
        )
    except KeyboardInterrupt:
        log.info("[TRAIN] KeyboardInterrupt received — stopping early and saving ...")
    except Exception:
        log.error("[TRAIN] Unexpected exception during training:\n" + traceback.format_exc())
        raise
    finally:
        # ── Always save a final model ──────────────────────────────────────────
        log.info(SEP)
        log.info("[STEP 8] Saving final model ...")
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            model.save(str(FINAL_MODEL_PATH))
            log.info(f"  Final model saved to: {FINAL_MODEL_PATH}")
        except Exception:
            log.error("Failed to save final model:\n" + traceback.format_exc())

        # ── Close environments ─────────────────────────────────────────────────
        try:
            train_vec_env.close()
            val_env.close()
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════════════════════════
    # STEP 9: Final summary
    # ═══════════════════════════════════════════════════════════════════════════

    wall_time = time.time() - train_start_time
    total_trained = model.num_timesteps

    # Count saved checkpoints
    n_checkpoints = len(glob.glob(str(CHECKPOINTS_DIR / "checkpoint_*.zip")))

    log.info(SEP)
    log.info("  TRAINING COMPLETE — FINAL SUMMARY")
    log.info(SEP)
    log.info(f"  Wall-clock training time : {str(timedelta(seconds=int(wall_time)))}")
    log.info(f"  Total timesteps trained  : {total_trained:,}")
    log.info(f"  Best val Sharpe          : {validation_callback.best_sharpe:.4f} "
             f"(at step {validation_callback.best_sharpe_step:,})")
    log.info(f"  Best model path          : {BEST_MODEL_PATH}")
    log.info(f"  Final model path         : {FINAL_MODEL_PATH}")
    log.info(f"  Checkpoints saved        : {n_checkpoints}")

    try:
        import psutil
        proc = psutil.Process(os.getpid())
        mem_mb = proc.memory_info().rss / 1024 / 1024
        log.info(f"  Peak RSS memory          : {mem_mb:.1f} MB")
    except ImportError:
        pass  # psutil not required

    log.info(SEP)
    log.info("  Done. Goodbye.")
    log.info(SEP)