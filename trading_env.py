"""
trading_env.py — Gymnasium Custom Trading Environment
======================================================
Simulates intraday CFD trading on US100 1-minute bars.

Each episode corresponds to exactly one trading day. The agent observes
a 33-dimensional vector at each bar and selects from 5 discrete actions.
Trade execution is always deferred to the NEXT bar's Open price to
prevent look-ahead bias.

Usage
-----
  python trading_env.py          # runs a built-in self-test
  from training.trading_env import TradingEnv  # import in training scripts
"""

import gymnasium
import numpy as np
from config import (
    OBSERVATION_DIM, NUM_ACTIONS,
    INITIAL_BALANCE, RISK_PER_TRADE, SPREAD_PIPS,
    ATR_SL_MULTIPLIER, ATR_SL_FALLBACK_MULTIPLIER, ATR_FALLBACK_THRESHOLD,
    MIN_LOT_SIZE, MAX_LOT_SIZE, LOT_STEP, EPSILON,
    REWARD_QUALITY_BONUS_THRESHOLD, REWARD_QUALITY_BONUS_SCALE,
    REWARD_DRAWDOWN_LAMBDA, REWARD_DRAWDOWN_THRESHOLD,
    REWARD_FORCED_CLOSE_PENALTY, REWARD_INVALID_ACTION_PENALTY,
    REWARD_OVERTRADE_PENALTY, REWARD_OVERTRADE_THRESHOLD,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helper: clamp values to safe observation range
# ──────────────────────────────────────────────────────────────────────────────
_OBS_CLIP = 10.0


class TradingEnv(gymnasium.Env):
    """
    Gymnasium-compatible intraday CFD trading environment.

    Parameters
    ----------
    features : np.ndarray, shape (n_rows, 27), dtype float32
        Normalised market features for every bar.
    ohlc : np.ndarray, shape (n_rows, 4), dtype float32
        Raw OHLC prices [Open, High, Low, Close].
    atr : np.ndarray, shape (n_rows,), dtype float32
        Raw ATR_14 values used for stop-loss sizing.
    timestamps : np.ndarray of datetime64, shape (n_rows,)
        Bar timestamps (used for diagnostics / info dicts).
    trading_days : list[dict]
        Each dict has keys ``date``, ``weekday``, ``start_idx``,
        ``end_idx``, ``force_close_idx``.
    monthly_boundaries : list[dict]
        Each dict has keys ``year``, ``month``, ``day_indices``
        (list of indices into trading_days that belong to that month).
    mode : str, default "train"
        One of ``"train"``, ``"val"``, ``"test"``.
        - train  : episodes are sampled randomly; equity resets each episode.
        - val/test: episodes iterate sequentially; equity carries over within
                    a calendar month and resets at month boundaries.
    """

    metadata = {"render_modes": []}

    # ──────────────────────────────────────────────────────────────────────────
    def __init__(
        self,
        features: np.ndarray,
        ohlc: np.ndarray,
        atr: np.ndarray,
        timestamps: np.ndarray,
        trading_days: list,
        monthly_boundaries: list,
        mode: str = "train",
    ) -> None:
        super().__init__()

        # ── Raw data ──────────────────────────────────────────────────────────
        self.features = features
        self.ohlc = ohlc
        self.atr = atr
        self.timestamps = timestamps
        self.trading_days = trading_days
        self.monthly_boundaries = monthly_boundaries
        self.mode = mode

        # ── Spaces ────────────────────────────────────────────────────────────
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBSERVATION_DIM,),
            dtype=np.float32,
        )
        self.action_space = gymnasium.spaces.Discrete(NUM_ACTIONS)

        # ── Build a lookup: trading_day_index → (year, month) ─────────────────
        # Used for monthly equity resets in val/test mode.
        self._day_to_month: dict[int, tuple[int, int]] = {}
        for mb in monthly_boundaries:
            for di in mb["day_indices"]:
                self._day_to_month[di] = (mb["year"], mb["month"])

        # ── Sequential iterator state (val/test) ──────────────────────────────
        self._day_pointer: int = 0
        self._last_month: tuple[int, int] | None = None  # (year, month)

        # ── Account state (initialised properly in reset()) ───────────────────
        self.equity: float = INITIAL_BALANCE
        self.month_start_equity: float = INITIAL_BALANCE
        self.daily_start_equity: float = INITIAL_BALANCE
        self.daily_pnl: float = 0.0
        self.trades_today: int = 0

        # ── Position state ────────────────────────────────────────────────────
        self.position: int = 0          # 0=flat, 1=long, -1=short
        self.entry_price: float = 0.0
        self.stop_loss: float = 0.0
        self.lot_size: float = 0.0
        self.entry_step: int = 0

        # ── Episode bounds ────────────────────────────────────────────────────
        self.current_step: int = 0
        self.episode_end_idx: int = 0
        self.force_close_idx: int = 0

        # ── RNG ───────────────────────────────────────────────────────────────
        self._np_rng = np.random.default_rng()

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_unrealized_pnl(self) -> float:
        """Return current unrealized P&L based on position and current close."""
        if self.position == 0:
            return 0.0
        safe_idx = min(self.current_step, len(self.ohlc) - 1)
        close = float(self.ohlc[safe_idx, 3])
        if self.position == 1:
            return (close - self.entry_price) * self.lot_size
        else:  # short
            return (self.entry_price - close) * self.lot_size

    def _compute_lot_size(self, sl_distance: float) -> float:
        """
        Compute position size from stop-loss distance.

        Parameters
        ----------
        sl_distance : float
            Distance in price units between entry and stop-loss.

        Returns
        -------
        float
            Lot size clipped to [MIN_LOT_SIZE, MAX_LOT_SIZE] and rounded
            to the nearest LOT_STEP.
        """
        raw = RISK_PER_TRADE / (sl_distance + EPSILON)
        rounded = round(raw / LOT_STEP) * LOT_STEP
        return float(np.clip(rounded, MIN_LOT_SIZE, MAX_LOT_SIZE))

    def _close_position(self, close_price: float, reason: str) -> dict:
        """
        Realise P&L, update equity, and reset position state.

        Parameters
        ----------
        close_price : float
            The price at which the position is closed.
        reason : str
            One of ``"action"``, ``"stop_loss"``, ``"forced"``.

        Returns
        -------
        dict
            Trade details: pnl, r_multiple, direction, duration, reason.
        """
        if self.position == 1:
            pnl = (close_price - self.entry_price) * self.lot_size
        else:
            pnl = (self.entry_price - close_price) * self.lot_size

        r_multiple = pnl / RISK_PER_TRADE
        duration = self.current_step - self.entry_step
        direction = self.position

        # Update account
        self.equity += pnl
        self.daily_pnl += pnl

        # Reset position
        prev_position = self.position
        self.position = 0
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.lot_size = 0.0
        self.entry_step = 0

        return {
            "pnl": pnl,
            "r_multiple": r_multiple,
            "direction": direction,
            "duration": duration,
            "reason": reason,
        }

    def _get_next_day_index(self) -> int:
        """
        Return the next trading day index for sequential (val/test) iteration.

        Wraps back to index 0 when all days are exhausted. Applies monthly
        equity resets at calendar-month boundaries.

        Returns
        -------
        int
            Index into ``self.trading_days``.
        """
        idx = self._day_pointer
        self._day_pointer = (self._day_pointer + 1) % len(self.trading_days)

        # Monthly equity reset
        ym = self._day_to_month.get(idx)
        if ym is not None and ym != self._last_month:
            self.equity = INITIAL_BALANCE
            self.month_start_equity = INITIAL_BALANCE
            self._last_month = ym

        return idx

    def _get_observation(self) -> np.ndarray:
        """
        Build and return the 33-dimensional observation vector for the
        current bar, clipped to [-10, 10].

        Returns
        -------
        np.ndarray, shape (33,), dtype float32
        """
        obs = np.empty(OBSERVATION_DIM, dtype=np.float32)

        # [0:27] — market features
        safe_idx = min(self.current_step, len(self.features) - 1)
        obs[0:27] = self.features[safe_idx]

        # [27] — position direction
        obs[27] = float(self.position)

        # [28] — unrealized P&L in R-multiples
        unrealized = self._compute_unrealized_pnl()
        obs[28] = unrealized / RISK_PER_TRADE

        # [29] — time in position (bars)
        if self.position != 0:
            obs[29] = (self.current_step - self.entry_step) / 1440.0
        else:
            obs[29] = 0.0

        # [30] — daily P&L normalised (includes unrealized)
        obs[30] = (self.equity + unrealized - self.daily_start_equity) / INITIAL_BALANCE

        # [31] — trades today normalised
        obs[31] = self.trades_today / 10.0

        # [32] — bars until forced close
        obs[32] = (self.force_close_idx - self.current_step) / 1440.0

        return np.clip(obs, -_OBS_CLIP, _OBS_CLIP)

    # ──────────────────────────────────────────────────────────────────────────
    # Gymnasium API
    # ──────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """
        Begin a new episode (one trading day).

        Parameters
        ----------
        seed : int or None
            Passed to the parent class; seeds ``self._np_rng``.
        options : dict or None
            Unused; kept for API compatibility.

        Returns
        -------
        observation : np.ndarray, shape (33,)
        info : dict
        """
        super().reset(seed=seed)
        if seed is not None:
            self._np_rng = np.random.default_rng(seed)

        # ── Select trading day ────────────────────────────────────────────────
        if self.mode == "train":
            day_idx = int(self._np_rng.integers(0, len(self.trading_days)))
            # In train mode: always reset equity so each episode is independent.
            self.equity = INITIAL_BALANCE
            self.month_start_equity = INITIAL_BALANCE
        else:
            day_idx = self._get_next_day_index()

        day = self.trading_days[day_idx]

        # ── Episode bounds ────────────────────────────────────────────────────
        self.current_step = int(day["start_idx"])
        self.episode_end_idx = int(day["end_idx"])
        self.force_close_idx = int(day["force_close_idx"])

        # ── Position state ────────────────────────────────────────────────────
        self.position = 0
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.lot_size = 0.0
        self.entry_step = 0

        # ── Daily counters ────────────────────────────────────────────────────
        self.daily_pnl = 0.0
        self.trades_today = 0
        self.daily_start_equity = self.equity

        info = {
            "day_date": day.get("date", ""),
            "start_idx": self.current_step,
            "end_idx": self.episode_end_idx,
            "equity": self.equity,
        }

        return self._get_observation(), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Process one bar.

        Parameters
        ----------
        action : int
            0=HOLD, 1=OPEN_LONG, 2=OPEN_SHORT, 3=CLOSE_POSITION,
            4=HOLD_POSITION.

        Returns
        -------
        observation : np.ndarray
        reward : float
        terminated : bool
        truncated : bool  (always False)
        info : dict
        """
        reward = 0.0

        # Flags accumulated during this step
        trade_closed = False
        trade_pnl = 0.0
        trade_r_multiple = 0.0
        trade_direction = 0
        trade_duration = 0
        stop_loss_hit = False
        forced_close = False
        invalid_action = False
        # Track whether current_step was already advanced by an action
        step_advanced = False

        # ── Phase 1: Forced close (time-based) ───────────────────────────────
        if self.current_step >= self.force_close_idx and self.position != 0:
            close_px = float(self.ohlc[self.current_step, 3])
            td = self._close_position(close_px, "forced")
            trade_closed = True
            trade_pnl = td["pnl"]
            trade_r_multiple = td["r_multiple"]
            trade_direction = td["direction"]
            trade_duration = td["duration"]
            forced_close = True
            reward += REWARD_FORCED_CLOSE_PENALTY

        # ── Phase 2: Stop-loss check (intrabar) ──────────────────────────────
        if not trade_closed and self.position != 0:
            bar_low = float(self.ohlc[self.current_step, 2])
            bar_high = float(self.ohlc[self.current_step, 1])
            stopped = False

            if self.position == 1 and bar_low <= self.stop_loss:
                stopped = True
            elif self.position == -1 and bar_high >= self.stop_loss:
                stopped = True

            if stopped:
                td = self._close_position(self.stop_loss, "stop_loss")
                trade_closed = True
                trade_pnl = td["pnl"]
                trade_r_multiple = td["r_multiple"]
                trade_direction = td["direction"]
                trade_duration = td["duration"]
                stop_loss_hit = True

        # ── Phase 3: Agent action ─────────────────────────────────────────────
        if not trade_closed and not forced_close:
            if action == 0:
                # HOLD (flat only)
                if self.position != 0:
                    reward += REWARD_INVALID_ACTION_PENALTY
                    invalid_action = True
                # else: do nothing

            elif action == 1:
                # OPEN LONG
                can_open = (
                    self.position == 0
                    and self.current_step + 1 <= self.episode_end_idx
                    and self.current_step < self.force_close_idx
                )
                if can_open:
                    exec_px = float(self.ohlc[self.current_step + 1, 0]) + SPREAD_PIPS
                    atr_val = float(self.atr[self.current_step])
                    if atr_val < ATR_FALLBACK_THRESHOLD:
                        sl_dist = atr_val * ATR_SL_FALLBACK_MULTIPLIER
                    else:
                        sl_dist = atr_val * ATR_SL_MULTIPLIER
                    sl_dist = max(sl_dist, EPSILON)  # guard against zero ATR

                    lot = self._compute_lot_size(sl_dist)
                    self.position = 1
                    self.entry_price = exec_px
                    self.stop_loss = exec_px - sl_dist
                    self.lot_size = lot
                    self.current_step += 1
                    self.entry_step = self.current_step
                    self.trades_today += 1
                    step_advanced = True
                else:
                    reward += REWARD_INVALID_ACTION_PENALTY
                    invalid_action = True

            elif action == 2:
                # OPEN SHORT
                can_open = (
                    self.position == 0
                    and self.current_step + 1 <= self.episode_end_idx
                    and self.current_step < self.force_close_idx
                )
                if can_open:
                    exec_px = float(self.ohlc[self.current_step + 1, 0]) - SPREAD_PIPS
                    atr_val = float(self.atr[self.current_step])
                    if atr_val < ATR_FALLBACK_THRESHOLD:
                        sl_dist = atr_val * ATR_SL_FALLBACK_MULTIPLIER
                    else:
                        sl_dist = atr_val * ATR_SL_MULTIPLIER
                    sl_dist = max(sl_dist, EPSILON)

                    lot = self._compute_lot_size(sl_dist)
                    self.position = -1
                    self.entry_price = exec_px
                    self.stop_loss = exec_px + sl_dist
                    self.lot_size = lot
                    self.current_step += 1
                    self.entry_step = self.current_step
                    self.trades_today += 1
                    step_advanced = True
                else:
                    reward += REWARD_INVALID_ACTION_PENALTY
                    invalid_action = True

            elif action == 3:
                # CLOSE POSITION
                can_close = (
                    self.position != 0
                    and self.current_step + 1 <= self.episode_end_idx
                )
                if can_close:
                    close_px = float(self.ohlc[self.current_step + 1, 0])
                    self.current_step += 1
                    step_advanced = True
                    td = self._close_position(close_px, "action")
                    trade_closed = True
                    trade_pnl = td["pnl"]
                    trade_r_multiple = td["r_multiple"]
                    trade_direction = td["direction"]
                    trade_duration = td["duration"]
                else:
                    reward += REWARD_INVALID_ACTION_PENALTY
                    invalid_action = True

            elif action == 4:
                # HOLD POSITION
                if self.position == 0:
                    reward += REWARD_INVALID_ACTION_PENALTY
                    invalid_action = True
                # else: do nothing (hold in trade)

        # ── Phase 4: Advance time ─────────────────────────────────────────────
        if not step_advanced:
            self.current_step += 1

        # ── Phase 5: Compute reward ───────────────────────────────────────────

        # 1) Step P&L reward (per-bar mark-to-market while in a position)
        if self.position != 0 and self.current_step > 0:
            # Close-to-Close price change on the bar we just landed on
            prev_close = float(self.ohlc[self.current_step - 1, 3])
            curr_close = float(self.ohlc[self.current_step, 3])
            price_change = curr_close - prev_close
            step_pnl = price_change * self.lot_size * self.position
            reward += step_pnl / RISK_PER_TRADE

        # 2) Trade close quality bonus
        if trade_closed:
            if trade_r_multiple > 0:
                quality_bonus = REWARD_QUALITY_BONUS_SCALE * max(
                    0.0, trade_r_multiple - REWARD_QUALITY_BONUS_THRESHOLD
                )
                reward += quality_bonus

        # 3) Drawdown penalty
        unrealized = self._compute_unrealized_pnl()
        current_equity_with_unrealized = self.equity + unrealized
        daily_dd = (
            self.daily_start_equity - current_equity_with_unrealized
        ) / INITIAL_BALANCE
        daily_dd = max(daily_dd, 0.0)  # only penalise drawdown, not gain
        if daily_dd > REWARD_DRAWDOWN_THRESHOLD:
            reward += -REWARD_DRAWDOWN_LAMBDA * (
                daily_dd - REWARD_DRAWDOWN_THRESHOLD
            ) ** 2

        # 4) Forced close penalty was already added in Phase 1.

        # 5) Invalid action penalty was already added in Phase 3.

        # 6) Overtrading penalty
        if self.trades_today > REWARD_OVERTRADE_THRESHOLD:
            reward += REWARD_OVERTRADE_PENALTY

        # ── Phase 6: Check termination ────────────────────────────────────────
        terminated = self.current_step >= self.episode_end_idx

        if terminated and self.position != 0:
            # Force close at last bar's Close
            last_close = float(self.ohlc[self.episode_end_idx, 3])
            td = self._close_position(last_close, "forced")
            trade_closed = True
            trade_pnl = td["pnl"]
            trade_r_multiple = td["r_multiple"]
            trade_direction = td["direction"]
            trade_duration = td["duration"]
            forced_close = True
            reward += REWARD_FORCED_CLOSE_PENALTY

        truncated = False

        # ── Phase 7: Build info dict ──────────────────────────────────────────
        info = {
            "equity": self.equity,
            "daily_pnl": self.daily_pnl,
            "trades_today": self.trades_today,
            "position": self.position,
            "unrealized_pnl": unrealized,
            "daily_drawdown": daily_dd,
            "trade_closed": trade_closed,
            "trade_pnl": trade_pnl,
            "trade_r_multiple": trade_r_multiple,
            "trade_direction": trade_direction,
            "trade_duration": trade_duration,
            "stop_loss_hit": stop_loss_hit,
            "forced_close": forced_close,
            "invalid_action": invalid_action,
        }

        # Guard: keep current_step within array bounds for final obs
        obs = self._get_observation()

        return obs, float(reward), terminated, truncated, info


# ──────────────────────────────────────────────────────────────────────────────
# Self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running TradingEnv self-test …")

    REQUIRED_INFO_KEYS = {
        "equity", "daily_pnl", "trades_today", "position",
        "unrealized_pnl", "daily_drawdown", "trade_closed",
        "trade_pnl", "trade_r_multiple", "trade_direction",
        "trade_duration", "stop_loss_hit", "forced_close", "invalid_action",
    }

    rng = np.random.default_rng(42)
    N_BARS = 1000

    # ── Synthetic OHLC (random walk starting at 15000) ────────────────────────
    prices = [15000.0]
    for _ in range(N_BARS - 1):
        prices.append(prices[-1] + rng.normal(0, 5))
    prices = np.array(prices, dtype=np.float32)

    ohlc = np.zeros((N_BARS, 4), dtype=np.float32)
    for i in range(N_BARS):
        o = prices[i]
        noise_h = abs(rng.normal(0, 5))
        noise_l = abs(rng.normal(0, 5))
        c = o + rng.normal(0, 3)
        ohlc[i] = [o, max(o, c) + noise_h, min(o, c) - noise_l, c]

    # ── Synthetic features & ATR ──────────────────────────────────────────────
    features = rng.standard_normal((N_BARS, 27)).astype(np.float32)
    atr = np.full(N_BARS, 10.0, dtype=np.float32)
    base = np.datetime64("2024-01-02T01:05")
    timestamps = np.array(
        [base + np.timedelta64(i, 'm') for i in range(N_BARS)],
        dtype="datetime64[m]",
    )  # dummy — exactly N_BARS elements to match features/ohlc/atr

    # ── Two trading days of 500 bars each ─────────────────────────────────────
    trading_days = [
        {
            "date": "2024-01-02",
            "weekday": 1,
            "start_idx": 0,
            "end_idx": 499,
            "force_close_idx": 490,
        },
        {
            "date": "2024-01-03",
            "weekday": 2,
            "start_idx": 500,
            "end_idx": 999,
            "force_close_idx": 990,
        },
    ]

    monthly_boundaries = [
        {
            "year": 2024,
            "month": 1,
            "day_indices": [0, 1],
        }
    ]

    env = TradingEnv(
        features=features,
        ohlc=ohlc,
        atr=atr,
        timestamps=timestamps,
        trading_days=trading_days,
        monthly_boundaries=monthly_boundaries,
        mode="test",
    )

    # ── Run both episodes ─────────────────────────────────────────────────────
    episode_rewards = []
    for ep in range(2):
        obs, info = env.reset(seed=ep)

        assert obs.shape == (33,), f"Bad obs shape on reset: {obs.shape}"
        assert np.all(np.isfinite(obs)), "Non-finite values in reset obs"

        total_reward = 0.0
        done = False
        step_count = 0

        while not done:
            act = env.action_space.sample()
            obs, rew, terminated, truncated, info = env.step(act)

            assert obs.shape == (33,), (
                f"Ep {ep}, step {step_count}: bad obs shape {obs.shape}"
            )
            assert np.all(np.isfinite(obs)), (
                f"Ep {ep}, step {step_count}: non-finite obs"
            )
            assert np.isfinite(rew), (
                f"Ep {ep}, step {step_count}: non-finite reward {rew}"
            )

            missing = REQUIRED_INFO_KEYS - info.keys()
            assert not missing, f"Missing info keys: {missing}"

            total_reward += rew
            done = terminated or truncated
            step_count += 1

        episode_rewards.append(total_reward)
        print(f"  Episode {ep}: {step_count} steps, total reward={total_reward:.4f}, "
              f"equity={info['equity']:.2f}")

    assert len(episode_rewards) == 2, "Did not complete 2 episodes"

    print()
    print("Self-test PASSED — TradingEnv is functional.")