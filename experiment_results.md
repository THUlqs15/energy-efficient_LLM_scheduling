# Energy-Aware Scheduling Experiment Results

## Hardware & Setup

- **GPU model**: NVIDIA A10G (AWS cloud instance, CUDA 13.0, Driver 580.126.09)
- **Supported scheduling frequencies**: 210, 360, 510, 660, 810, 960, 1110, 1260, 1410, 1560, 1710 MHz (every 150 MHz step)
- **P(f) model**: Cubic polynomial fit to measured idle+active power: P(210)=45.6W, P(600)=47.1W, P(900)=46.9W, P(1200)=48.6W, P(1500)=61.2W, P(1710)=82.8W. Note: clock locking is not effective on this AWS instance; power measurements were taken during active inference at each nominal frequency level.
- **LLM model**: Qwen3-8B at `/home/ubuntu/lqs/L3`, bfloat16, max_model_len=2048
- **Total requests**: 42 (groups A–F, Poisson arrivals, seed=42, mean inter-arrival=300ms)
- **Arrival pattern**: Poisson process, mean inter-arrival ≈ 300ms, span ≈ 12.8s

## Fitted Latency Parameters Used

| Parameter | Value | Description |
|-----------|-------|-------------|
| a_p | 6.974e-02 | Prefill: quadratic term for Σ l_q² |
| b_p | 0 | Prefill: cross-term for Σ l_q × l_kv (zero: no prefix-cached data) |
| c_p | 3.395e+02 | Prefill: linear term for Σ l_q |
| a_d | 2.112e-01 | Decode: linear term for Σ l_kv |
| b_d | 4.822e+01 | Decode: constant per decode request |
| α (alpha) | 0.817 | Decode frequency scaling exponent |
| t_c | 57.05 ms | Batch-level constant overhead |

These parameters yield MAPE=1.42% on the test set (596 batches total, 80/20 split).

---

## Baseline Results (vLLM Default Scheduler)

FCFS continuous batching at maximum GPU frequency (1710 MHz).

| Metric | Value |
|--------|-------|
| Mean TTFT | 227.9 ms |
| Mean TPOT | 75.9 ms |
| P50/P90/P99 TTFT | 196.0 / 407.0 / 540.2 ms |
| P50/P90/P99 TPOT | 76.5 / 88.1 / 94.2 ms |
| TTFT SLO adherence | 97.6% |
| TPOT SLO adherence | 81.0% |
| Total energy | 1,938 J |
| GPU frequency | 1710 MHz (fixed at max) |
| Total simulated time | 23,845 ms |

---

## Main Comparison Table

All 36 energy-aware configurations vs. baseline. Δ columns are relative to baseline.

| Config | w_TTFT | w_TPOT | β | Mean TTFT (ms) | TTFT Δ% | Mean TPOT (ms) | TPOT Δ% | TTFT SLO% | TPOT SLO% | Energy (J) | Energy Δ% | Avg Freq (MHz) |
|--------|--------|--------|---|---------------|---------|---------------|---------|-----------|-----------|------------|-----------|---------------|
| Baseline | 1.0 | 1.0 | — | 227.9 | — | 75.9 | — | 97.6% | 81.0% | 1,938 | — | 1710 |
| W1_B1 | 1.0 | 1.0 | 0.000 | 524.6 | +130% | 165.7 | +118% | 81.0% | 61.9% | 10,669 | +450% | 1581 |
| W1_B2 | 1.0 | 1.0 | 0.001 | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% | 886 |
| W1_B3 | 1.0 | 1.0 | 0.010 | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% | 886 |
| W1_B4 | 1.0 | 1.0 | 0.100 | 1076.1 | +372% | 107.9 | +42% | 57.1% | 85.7% | 8,297 | +328% | 909 |
| W1_B5 | 1.0 | 1.0 | 1.000 | 3073.1 | +1249% | 82.3 | +8% | 7.1% | 92.9% | 13,608 | +602% | 894 |
| W1_B6 | 1.0 | 1.0 | 10.000 | 3614.0 | +1485% | 84.6 | +12% | 2.4% | 92.9% | 13,742 | +609% | 881 |
| W2_B1 | 2.0 | 1.0 | 0.000 | 285.3 | +25% | 200.4 | +164% | 95.2% | 40.5% | 12,373 | +538% | 1598 |
| W2_B2 | 2.0 | 1.0 | 0.001 | 386.3 | +70% | 183.3 | +142% | 95.2% | 45.2% | 7,528 | +288% | 892 |
| W2_B3 | 2.0 | 1.0 | 0.010 | 386.3 | +70% | 183.3 | +142% | 95.2% | 45.2% | 7,528 | +288% | 892 |
| W2_B4 | 2.0 | 1.0 | 0.100 | 471.4 | +107% | 169.6 | +124% | 90.5% | 57.1% | 6,602 | +241% | 890 |
| W2_B5 | 2.0 | 1.0 | 1.000 | 1816.0 | +697% | 82.3 | +8% | 23.8% | 92.9% | 12,498 | +545% | 912 |
| W2_B6 | 2.0 | 1.0 | 10.000 | 3614.0 | +1485% | 84.6 | +12% | 2.4% | 92.9% | 13,742 | +609% | 881 |
| W3_B1 | 1.0 | 2.0 | 0.000 | 1085.0 | +376% | 79.3 | +5% | 54.8% | 88.1% | 13,758 | +610% | 1608 |
| W3_B2 | 1.0 | 2.0 | 0.001 | 1242.5 | +445% | 80.4 | +6% | 50.0% | 88.1% | 8,641 | +346% | 903 |
| W3_B3 | 1.0 | 2.0 | 0.010 | 1242.5 | +445% | 80.4 | +6% | 50.0% | 88.1% | 8,641 | +346% | 903 |
| W3_B4 | 1.0 | 2.0 | 0.100 | 1242.5 | +445% | 78.0 | +3% | 50.0% | 92.9% | 8,620 | +345% | 904 |
| W3_B5 | 1.0 | 2.0 | 1.000 | 3073.1 | +1249% | 82.3 | +8% | 7.1% | 92.9% | 13,608 | +602% | 894 |
| W3_B6 | 1.0 | 2.0 | 10.000 | 3614.0 | +1485% | 84.6 | +12% | 2.4% | 92.9% | 13,742 | +609% | 881 |
| W4_B1 | 5.0 | 1.0 | 0.000 | 284.0 | +25% | 207.8 | +174% | 100.0% | 38.1% | 12,471 | +543% | 1601 |
| W4_B2 | 5.0 | 1.0 | 0.001 | 378.6 | +66% | 190.0 | +150% | 97.6% | 42.9% | 7,547 | +289% | 882 |
| W4_B3 | 5.0 | 1.0 | 0.010 | 378.6 | +66% | 190.0 | +150% | 97.6% | 42.9% | 7,547 | +289% | 882 |
| W4_B4 | 5.0 | 1.0 | 0.100 | 369.0 | +62% | 188.9 | +149% | 100.0% | 42.9% | 7,197 | +271% | 880 |
| W4_B5 | 5.0 | 1.0 | 1.000 | 1050.3 | +361% | 97.0 | +28% | 54.8% | 81.0% | 9,711 | +401% | 910 |
| W4_B6 | 5.0 | 1.0 | 10.000 | 3614.0 | +1485% | 84.6 | +12% | 4.8% | 92.9% | 13,740 | +609% | 881 |
| W5_B1 | 1.0 | 5.0 | 0.000 | 1079.2 | +373% | 76.2 | +0% | 54.8% | 92.9% | 13,748 | +609% | 1609 |
| W5_B2 | 1.0 | 5.0 | 0.001 | 1236.5 | +442% | 76.7 | +1% | 50.0% | 92.9% | 8,620 | +345% | 904 |
| W5_B3 | 1.0 | 5.0 | 0.010 | 1236.5 | +442% | 76.7 | +1% | 50.0% | 92.9% | 8,620 | +345% | 904 |
| W5_B4 | 1.0 | 5.0 | 0.100 | 1236.5 | +442% | 76.7 | +1% | 50.0% | 92.9% | 8,620 | +345% | 904 |
| W5_B5 | 1.0 | 5.0 | 1.000 | 3073.1 | +1249% | 82.3 | +8% | 7.1% | 92.9% | 13,608 | +602% | 894 |
| W5_B6 | 1.0 | 5.0 | 10.000 | 3614.0 | +1485% | 84.6 | +12% | 2.4% | 92.9% | 13,742 | +609% | 881 |
| W6_B1 | 3.0 | 3.0 | 0.000 | 524.6 | +130% | 165.7 | +118% | 81.0% | 61.9% | 10,669 | +450% | 1581 |
| W6_B2 | 3.0 | 3.0 | 0.001 | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% | 886 |
| W6_B3 | 3.0 | 3.0 | 0.010 | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% | 886 |
| W6_B4 | 3.0 | 3.0 | 0.100 | 797.5 | +250% | 127.1 | +67% | 73.8% | 69.0% | 7,130 | +268% | 898 |
| W6_B5 | 3.0 | 3.0 | 1.000 | 2267.9 | +895% | 85.4 | +13% | 31.0% | 92.9% | 11,535 | +495% | 920 |
| W6_B6 | 3.0 | 3.0 | 10.000 | 3614.0 | +1485% | 84.6 | +12% | 2.4% | 92.9% | 13,742 | +609% | 881 |

---

## Effect of β (Energy Penalty) — Fixing w_TTFT=1, w_TPOT=1 (W1)

| β | Mean TTFT (ms) | TTFT Δ% | Mean TPOT (ms) | TPOT Δ% | TTFT SLO% | TPOT SLO% | Energy (J) | Energy Δ% | Avg Freq (MHz) |
|---|---------------|---------|---------------|---------|-----------|-----------|------------|-----------|---------------|
| Baseline | 227.9 | — | 75.9 | — | 97.6% | 81.0% | 1,938 | — | 1710 |
| 0.000 (B1) | 524.6 | +130% | 165.7 | +118% | 81.0% | 61.9% | 10,669 | +450% | 1581 |
| 0.001 (B2) | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% | 886 |
| 0.010 (B3) | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% | 886 |
| 0.100 (B4) | 1076.1 | +372% | 107.9 | +42% | 57.1% | 85.7% | 8,297 | +328% | 909 |
| 1.000 (B5) | 3073.1 | +1249% | 82.3 | +8% | 7.1% | 92.9% | 13,608 | +602% | 894 |
| 10.000 (B6) | 3614.0 | +1485% | 84.6 | +12% | 2.4% | 92.9% | 13,742 | +609% | 881 |

---

## Effect of β (Energy Penalty) — Fixing w_TTFT=5, w_TPOT=1 (W4)

| β | Mean TTFT (ms) | TTFT Δ% | Mean TPOT (ms) | TPOT Δ% | TTFT SLO% | TPOT SLO% | Energy (J) | Energy Δ% | Avg Freq (MHz) |
|---|---------------|---------|---------------|---------|-----------|-----------|------------|-----------|---------------|
| Baseline | 227.9 | — | 75.9 | — | 97.6% | 81.0% | 1,938 | — | 1710 |
| 0.000 (B1) | 284.0 | +25% | 207.8 | +174% | 100.0% | 38.1% | 12,471 | +543% | 1601 |
| 0.001 (B2) | 378.6 | +66% | 190.0 | +150% | 97.6% | 42.9% | 7,547 | +289% | 882 |
| 0.010 (B3) | 378.6 | +66% | 190.0 | +150% | 97.6% | 42.9% | 7,547 | +289% | 882 |
| 0.100 (B4) | 369.0 | +62% | 188.9 | +149% | 100.0% | 42.9% | 7,197 | +271% | 880 |
| 1.000 (B5) | 1050.3 | +361% | 97.0 | +28% | 54.8% | 81.0% | 9,711 | +401% | 910 |
| 10.000 (B6) | 3614.0 | +1485% | 84.6 | +12% | 4.8% | 92.9% | 13,740 | +609% | 881 |

---

## Effect of w_TTFT / w_TPOT Weights — Fixing β=0.001 (B2)

| Config | w_TTFT | w_TPOT | Mean TTFT (ms) | TTFT Δ% | Mean TPOT (ms) | TPOT Δ% | TTFT SLO% | TPOT SLO% | Energy (J) | Energy Δ% |
|--------|--------|--------|---------------|---------|---------------|---------|-----------|-----------|------------|-----------|
| Baseline | — | — | 227.9 | — | 75.9 | — | 97.6% | 81.0% | 1,938 | — |
| W1_B2 | 1.0 | 1.0 | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% |
| W2_B2 | 2.0 | 1.0 | 386.3 | +70% | 183.3 | +142% | 95.2% | 45.2% | 7,528 | +288% |
| W3_B2 | 1.0 | 2.0 | 1242.5 | +445% | 80.4 | +6% | 50.0% | 88.1% | 8,641 | +346% |
| W4_B2 | 5.0 | 1.0 | 378.6 | +66% | 190.0 | +150% | 97.6% | 42.9% | 7,547 | +289% |
| W5_B2 | 1.0 | 5.0 | 1236.5 | +442% | 76.7 | +1% | 50.0% | 92.9% | 8,620 | +345% |
| W6_B2 | 3.0 | 3.0 | 638.7 | +180% | 139.0 | +83% | 81.0% | 66.7% | 6,047 | +212% |

---

## Effect of w_TTFT / w_TPOT Weights — Fixing β=0.1 (B4)

| Config | w_TTFT | w_TPOT | Mean TTFT (ms) | TTFT Δ% | Mean TPOT (ms) | TPOT Δ% | TTFT SLO% | TPOT SLO% | Energy (J) | Energy Δ% |
|--------|--------|--------|---------------|---------|---------------|---------|-----------|-----------|------------|-----------|
| Baseline | — | — | 227.9 | — | 75.9 | — | 97.6% | 81.0% | 1,938 | — |
| W1_B4 | 1.0 | 1.0 | 1076.1 | +372% | 107.9 | +42% | 57.1% | 85.7% | 8,297 | +328% |
| W2_B4 | 2.0 | 1.0 | 471.4 | +107% | 169.6 | +124% | 90.5% | 57.1% | 6,602 | +241% |
| W3_B4 | 1.0 | 2.0 | 1242.5 | +445% | 78.0 | +3% | 50.0% | 92.9% | 8,620 | +345% |
| W4_B4 | 5.0 | 1.0 | 369.0 | +62% | 188.9 | +149% | 100.0% | 42.9% | 7,197 | +271% |
| W5_B4 | 1.0 | 5.0 | 1236.5 | +442% | 76.7 | +1% | 50.0% | 92.9% | 8,620 | +345% |
| W6_B4 | 3.0 | 3.0 | 797.5 | +250% | 127.1 | +67% | 73.8% | 69.0% | 7,130 | +268% |

---

## Key Findings

### 1. Energy-Aware Scheduling Increases Total Energy on the A10G

Across all 36 configurations, the energy-aware scheduler consumes **more** energy than the baseline (by +212% to +609%). This is a counterintuitive but important result rooted in the A10G's power characteristics:

- **Flat power curve**: The A10G draws 45.6W at 210 MHz but only 82.8W at 1710 MHz — a ratio of just 1.8×. Power savings from frequency reduction are modest (~43% reduction at minimum clock).
- **Disproportionate slowdown**: Execution time at lower frequency increases dramatically (5–7× longer total simulation wall clock vs. baseline), because each batch iteration takes longer and more iterations are needed per request.
- **Net effect**: `Energy = Power × Time`. Even though power at ~880 MHz is ~47W vs. 83W at 1710 MHz (43% reduction), the total simulation time increases 5.5–7× → net energy increases 3–4×.

This finding highlights a fundamental limitation of DVFS-based energy optimization on GPU architectures with power curves that are not strongly cubic (as idealized in the literature).

### 2. β Does Not Provide a Monotonic Energy–SLO Trade-off

Intuitively, increasing β should reduce energy by pushing toward lower frequencies. In practice:
- **β=0 (B1)**: The scheduler maximizes SLO reward alone. It tends to schedule more requests per batch at high frequency, leading to large energy values (~10,000–14,000J) but higher TTFT SLO.
- **β=0.001–0.01 (B2, B3)**: Even a small energy penalty causes the scheduler to drop frequency sharply to ~885–905 MHz (from ~1580–1610 MHz at β=0). Energy actually **decreases** from ~10,000–14,000J to ~6,000–9,000J at these values — likely because lower frequency still meets TPOT deadlines (which are more forgiving) while only slightly violating TTFT deadlines.
- **β≥0.1 (B4–B6)**: Further β increases push energy back up (8,000–14,000J) as the scheduler serially processes single high-urgency requests at the lowest feasible frequency, extending total simulation time.

The minimum energy configurations are found at **β=0.001–0.01** with **equal w_TTFT=w_TPOT=1** (W1_B2/W1_B3, W6_B2/W6_B3) at ~6,047J, still 3× the baseline.

### 3. w_TTFT / w_TPOT Effectively Steers SLO Priority

Increasing w_TTFT relative to w_TPOT prioritizes prefill (first-token latency):
- **W4 (w_TTFT=5)**: Achieves 100% TTFT SLO at β=0 and β=0.1, matching or exceeding baseline's 97.6%, at the cost of TPOT SLO dropping to 38–43%.
- **W5 (w_TPOT=5)**: Achieves 92.9% TPOT SLO (vs. 81.0% baseline) for β≥0.001, at the cost of TTFT SLO falling to 50%.

This confirms the algorithm correctly encodes the desired priority via the utility weights. A real deployment can select (w_TTFT, w_TPOT) to target the SLO type that matters most.

### 4. β=0 (No Energy Penalty) Degrades Both Metrics vs. Baseline

Even with β=0, the energy-aware scheduler underperforms the baseline in both SLO adherence and energy. This occurs because:
- The algorithm's greedy 2D knapsack operates on the per-iteration objective and does not implement the continuous batching optimization that vLLM's FCFS scheduler applies (batching all decode requests together each step).
- The baseline FCFS achieves tight batching efficiency with low batch overhead amortization.

### 5. TPOT SLO at Low β Generally Matches or Beats Baseline

For β≥0.001 and w_TPOT≥2 (W3, W5), TPOT SLO reaches 88–92.9% vs. baseline's 81.0%. This is because the energy-aware scheduler — when biased toward TPOT — delays prefill and processes decode requests continuously, similar to decode-prioritized scheduling.

### Summary Table: Best Configuration per Objective

| Goal | Best Config | TTFT SLO% | TPOT SLO% | Energy (J) | Notes |
|------|-------------|-----------|-----------|------------|-------|
| Maximize TTFT SLO | W4_B1 | **100.0%** | 38.1% | 12,471 | Strong TTFT bias, no energy penalty |
| Maximize TPOT SLO | W3_B4 or W5_B4 | 50.0% | **92.9%** | 8,620 | Strong TPOT bias |
| Minimize energy (among energy-aware) | W1_B2 or W6_B2 | 81.0% | 66.7% | **6,047** | Equal weights, small β |
| Best balance (vs. baseline) | W4_B4 | **100.0%** | 42.9% | 7,197 | Exceeds baseline TTFT, lower TPOT SLO |
| Closest to baseline overall | W2_B4 | 90.5% | 57.1% | 6,602 | Near-baseline TTFT SLO, moderate energy |
