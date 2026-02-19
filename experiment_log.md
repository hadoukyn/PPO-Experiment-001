# RL Trading Agent — Experiment Log
> **US100 CFD | 1-Minute | RecurrentPPO | FTMO-Compliant Target**

---

## ⚠️ APPEND-ONLY RULES — READ BEFORE EDITING ⚠️

```
════════════════════════════════════════════════════════════════════════
  MANDATORY RULES FOR EVERY MODEL EDITING THIS DOCUMENT
════════════════════════════════════════════════════════════════════════

1. NEVER delete, overwrite, or modify any existing experiment entry.
   This is a permanent historical record. Every line ever written stays.

2. ALWAYS append new content at the BOTTOM of the file, below all
   previous entries. The file is strictly chronological.

3. ALWAYS increment the experiment number sequentially.
   Experiment 001 → Experiment 002 → Experiment 003 → etc.
   Never reuse, skip, or duplicate an experiment number.

4. EACH experiment entry contains exactly TWO sections:

     a) CHANGES — written BEFORE the experiment runs.
        Contains: hypothesis, config changes table, code changes,
        and a Claude Implementation Confirmation block.
        Written by: GPT-5.2 (proposed) + Claude (confirmed).

     b) RESULTS — written AFTER the experiment completes.
        Contains: training summary, validation metrics, backtest metrics,
        monthly breakdown, exit reason analysis, trade R-distribution.
        Written by: GPT-5.2 after reviewing all output files.

   The RESULTS section MUST remain "PENDING" until the experiment has
   fully run and all output files have been reviewed. Never pre-fill.

5. Use the EXACT section headers and table formats shown in Experiment 001.
   Do not rename headers, reformat tables, or change column names.
   Consistency is required so results can be compared across experiments.

6. When recording RESULTS, copy every metric EXACTLY as it appears in the
   output files (training_log.txt, evaluation_log.txt, backtest_report.txt,
   trade_journal.csv). Do not round, estimate, or paraphrase numbers.
   If a metric is unavailable, write "N/A" in that cell.

7. The CHANGES "Config Changes" table must list ONLY parameters that were
   actually changed relative to the PREVIOUS experiment.
   Do NOT list unchanged parameters. If nothing in config.py changed,
   write: "None — all changes are code-only."

8. The CHANGES "Code Changes" section must describe every non-config file
   modification using: filename, function or section name, and a plain-
   English description of what changed. No code snippets — prose only.

9. GPT-5.2 is responsible for:
   - Proposing the next experiment (CHANGES section, pre-run)
   - Appending the RESULTS section after the run completes
   - Writing the Claude implementation prompt for the next experiment,
     which itself instructs Claude to append the CHANGES section of the
     new experiment entry to this log

10. Claude is responsible for:
    - Implementing exactly what is specified in the GPT-5.2 prompt
    - Appending a "Claude Implementation Confirmation" block to the
      CHANGES section of the current experiment entry, listing every
      change made and confirming the exact value or logic implemented

11. The RESULTS section contains ONLY factual observed metrics.
    Root cause analysis, interpretations, and proposals belong in
    GPT-5.2's separate analysis output — NOT in this log.

12. Close every experiment entry with the exact marker:
      "— End of Experiment NNN —"
    on its own line, where NNN is the zero-padded experiment number.

════════════════════════════════════════════════════════════════════════
```

---

## Performance Targets (Reference)

| Metric | Target | FTMO Hard Limit |
|---|---|---|
| Monthly Profit | 5–10% of starting equity | 10% profit target (challenge) |
| Daily Drawdown | < 2–3% desired | **< 5% (HARD LIMIT)** |
| Monthly Drawdown | < 10% | **< 10% (HARD LIMIT)** |
| Trades per Day | 2–10 | N/A |
| Sharpe Ratio | > 2.0 | N/A |
| Avg R-Multiple | Positive; ideally > 1.0R | N/A |
| Win Rate | > 50% | N/A |
| Profit Factor | > 1.3 | N/A |

---

## System Architecture Summary (Baseline)

| Component | Detail |
|---|---|
| Algorithm | RecurrentPPO (sb3-contrib) with shared LSTM trunk |
| Environment | Custom Gymnasium TradingEnv — 1-day episodes |
| Observation | 33-dim: 27 market features + 6 position/account state dims |
| Action Space | Discrete(5): HOLD, OPEN_LONG, OPEN_SHORT, CLOSE_POSITION, HOLD_POSITION |
| Instrument | US100 CFD, 1-minute bars |
| Risk per Trade | 0.5% of initial balance ($50 on $10,000) |
| Stop Loss | 2× ATR_14 (4× fallback if ATR < 1.0) |
| Training Data | 2021-01-01 → 2023-12-31 (774 trading days) |
| Validation Data | 2024-01-01 → 2024-12-31 (261 trading days) |
| Test Data | 2025-01-01 → 2025-12-31 (out-of-sample) |
| Hardware | CPU only (Intel i7-6700HQ, 4 cores / 8 threads) |
| Total Parameters | 233,734 |

---

---

# EXPERIMENT 001

**Date:** 2026-02-19
**Status:** ⏳ RESULTS PENDING — GPT-5.2 TO APPEND AFTER ANALYSIS
**Experiment Number:** 001
**Label:** Baseline — First Training Run (Default Config)
**Proposed by:** N/A (Initial baseline)
**Implemented by:** N/A (Initial baseline)

---

### Hypothesis

Establish a fully functional baseline by training the RecurrentPPO agent with the default configuration on 5,000,000 timesteps and evaluating on the held-out test set (2025). This experiment validates that the pipeline is operational end-to-end and reveals the initial performance gaps relative to FTMO compliance targets.

---

### Config Changes (relative to previous experiment)

*N/A — this is the baseline. All values below represent the starting configuration.*

| Parameter | Value |
|---|---|
| `PPO_LEARNING_RATE_START` | 3e-4 |
| `PPO_LEARNING_RATE_END` | 1e-5 |
| `PPO_N_STEPS` | 512 |
| `PPO_BATCH_SIZE` | 128 |
| `PPO_N_EPOCHS` | 5 |
| `PPO_GAMMA` | 0.99 |
| `PPO_GAE_LAMBDA` | 0.95 |
| `PPO_CLIP_RANGE` | 0.2 |
| `PPO_ENT_COEF_START` | 0.01 |
| `PPO_ENT_COEF_END` | 0.001 |
| `PPO_VF_COEF` | 0.5 |
| `PPO_MAX_GRAD_NORM` | 0.5 |
| `LSTM_HIDDEN_SIZE` | 128 |
| `LSTM_NUM_LAYERS` | 1 |
| `NET_ARCH` | [128, 128] |
| `NUM_ENVS` | 4 |
| `TOTAL_TIMESTEPS` | 5,000,000 |
| `EVAL_FREQ` | 500,000 |
| `EARLY_STOP_PATIENCE` | 5 |
| `REWARD_QUALITY_BONUS_THRESHOLD` | 1.0R |
| `REWARD_QUALITY_BONUS_SCALE` | 0.1 |
| `REWARD_DRAWDOWN_LAMBDA` | 2.0 |
| `REWARD_DRAWDOWN_THRESHOLD` | 0.02 (2%) |
| `REWARD_FORCED_CLOSE_PENALTY` | -0.1 |
| `REWARD_INVALID_ACTION_PENALTY` | -0.001 |
| `REWARD_OVERTRADE_PENALTY` | -0.01 |
| `REWARD_OVERTRADE_THRESHOLD` | 10 trades/day |

### Code Changes

*N/A — baseline, no code modifications.*

### Claude Implementation Confirmation

*N/A — baseline, no changes to implement.*

---

### RESULTS

⏳ **PENDING — GPT-5.2 will append the completed Results section here after analysing the output files from this experiment run.**

*GPT-5.2: append the following subsections below this line, then delete this instruction line:*
*Training Summary | Validation Performance table | Backtest Performance table | Monthly Breakdown table | Exit Reason Analysis table | Trade R-Distribution table*

---

*— End of Experiment 001 —*

---

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- APPEND ALL NEW EXPERIMENT CONTENT BELOW THIS LINE.                         -->
<!-- DO NOT EDIT, MOVE, OR DELETE ANYTHING ABOVE THIS LINE UNDER ANY CIRCUMSTANCES. -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->
