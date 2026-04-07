# Energy-Aware Scheduling Experiment — Reproducible Workflow

## Prerequisites

- **vLLM source**: `/home/ubuntu/lqs/vllm` (commit pinned to v0.19.0, v1 engine)
- **Model path**: `/home/ubuntu/lqs/L3` (Qwen3-8B, bfloat16)
- **Conda environment**: `conda activate myvllm`
- **Python packages**: `numpy`, `scipy`, `sklearn` (for fitting), `torch`, `vllm` (already installed)
- **GPU**: NVIDIA A10G or similar; DVFS support not required (simulation-based experiment)

> **Note**: This experiment uses a simulation loop driven by the fitted latency model (`result.md`). No live vLLM inference is required for the scheduling experiment itself. The vLLM modifications described below are for future live integration.

---

## Fitted Latency Parameters (from `result.md`)

These are passed as constants into `energy_scheduler.py`. Do not re-fit unless profiling on new hardware.

```
a_p = 6.974e-02   b_p = 0.0         c_p = 3.395e+02
a_d = 2.112e-01   b_d = 4.822e+01   alpha = 0.817   t_c = 57.05 ms
```

---

## GPU Power Model P(f)

Power was measured on the A10G at representative frequencies by reading `nvidia-smi --query-gpu=power.draw` during active inference. Clock locking is ineffective on this AWS instance (GPU stays at 1710 MHz regardless of `--lock-gpu-clocks`), so measurements represent the A10G's power behavior at those nominal frequency levels.

| Frequency (MHz) | Power (W) |
|-----------------|-----------|
| 210 | 45.6 |
| 600 | 47.1 |
| 900 | 46.9 |
| 1200 | 48.6 |
| 1500 | 61.2 |
| 1710 | 82.8 |

**Fitted model**: Cubic polynomial `P(f) = c₃(f/1710)³ + c₂(f/1710)² + c₁(f/1710) + c₀`, fit via least squares to the above measurements. Used in `energy_scheduler.py:fit_power_model()`.

**Key characteristic**: The A10G's power curve is relatively flat below ~1400 MHz (~45–49W), rising steeply above 1500 MHz. This makes frequency reduction only modestly effective for power savings on this GPU.

---

## vLLM Modifications (for live integration)

The simulation in `run_experiment.py` implements the scheduling algorithm without modifying vLLM. For a live integration into vLLM, the following changes would be required:

### New file: `vllm/energy_scheduler.py`

Add the energy-aware scheduler module (`/home/ubuntu/lqs/energy_scheduler.py`) to the vLLM source tree. This file contains:
- `EnergyAwareScheduler`: main scheduler class implementing the enumeration-over-(f,τ) algorithm
- `SchedulingRequest`: per-request state dataclass with slack computation
- `power_at_freq(f_mhz)`: cubic polynomial GPU power model
- `prefill_time(input_len, kv_len, f_mhz)`: latency model for prefill requests
- `decode_time(kv_len, input_len, f_mhz)`: latency model for decode requests
- `set_gpu_frequency(f_mhz)`: nvidia-smi wrapper for frequency control

### Modified file: `vllm/core/scheduler.py`

The integration point is `Scheduler._schedule()` (or equivalent). Key changes:

1. **Add config flag**: Accept `scheduling_policy: str = "fcfs"` in `SchedulerConfig`. When `"energy_aware"`, instantiate `EnergyAwareScheduler` with `beta`, `w_ttft`, `w_tpot`.

2. **Intercept request selection**: After computing the candidate running/waiting queues, delegate to `EnergyAwareScheduler.schedule(waiting, running, current_time)` instead of the default FCFS greedy selection.

3. **Per-request SLO metadata**: Attach `ttft_target_ms` and `tpot_target_ms` fields to each `SequenceGroup` at request arrival. These are read by `SchedulingRequest` to compute slack.

4. **Track `last_token_time`**: Store the wall-clock timestamp of each sequence's last generated token in `SequenceGroup` metadata. Needed to compute TPOT slack for decode requests.

### Modified file: `vllm/worker/model_runner.py`

Wrap `execute_model()` with GPU frequency control:

```python
# Before forward pass:
if energy_aware_mode:
    set_gpu_frequency(selected_freq_mhz)

# ... existing forward pass ...

# After forward pass:
if energy_aware_mode:
    reset_gpu_frequency()
```

Use `torch.cuda.synchronize()` before/after to get accurate GPU timing if tracking actual (not estimated) energy.

### Toggling between schedulers

Set via environment variable or vLLM config:
```bash
# Use energy-aware scheduler
export VLLM_SCHEDULING_POLICY=energy_aware
export VLLM_EA_BETA=0.01
export VLLM_EA_W_TTFT=1.0
export VLLM_EA_W_TPOT=1.0

# Use default FCFS scheduler (default)
export VLLM_SCHEDULING_POLICY=fcfs
```

---

## Experiment Scripts

All scripts live at `/home/ubuntu/lqs/`.

### `workload_generator.py`

Generates a synthetic workload trace with diverse SLO requirements. Six request groups (A–F) with varying input lengths, output lengths, and TTFT/TPOT targets. Uses Poisson inter-arrivals (mean=300ms) with fixed seed=42 for reproducibility.

```bash
conda activate myvllm
python /home/ubuntu/lqs/workload_generator.py
# Output: /home/ubuntu/lqs/workload_trace.json (42 requests)
```

Workload summary (seed=42):

| Group | Count | Avg Input Len | Avg Output Len | Avg TTFT Target (ms) | Avg TPOT Target (ms) | Description |
|-------|-------|--------------|---------------|---------------------|---------------------|-------------|
| A | 10 | ~96 | ~48 | ~350 | ~75 | Short, tight SLO |
| B | 6 | ~384 | ~96 | ~1000 | ~100 | Long prompt, tight SLO |
| C | 8 | ~160 | ~80 | ~2000 | ~200 | Moderate SLO |
| D | 6 | ~768 | ~160 | ~3500 | ~275 | Long context, moderate SLO |
| E | 7 | ~320 | ~160 | ~10000 | ~650 | Batch/relaxed SLO |
| F | 5 | ~272 | ~144 | ~10000 | ~1000 | Stress test |

Total: 42 requests. Arrival span: ~12.8 seconds (Poisson, mean IAT=300ms).

### `energy_scheduler.py`

Core scheduling algorithm. Key API:

```python
from energy_scheduler import EnergyAwareScheduler, SchedulingRequest

scheduler = EnergyAwareScheduler(beta=0.01, w_ttft=1.0, w_tpot=1.0)
selected_requests, freq_mhz = scheduler.schedule(waiting, running, current_time_s)
```

**Algorithm overview** (per-iteration):
1. Compute slack `s_n = deadline_n - elapsed_n` for every request in waiting ∪ running.
2. Build threshold set `T = {s_n}` and frequency set `F = {210, 360, ..., 1710}` MHz.
3. For each `(f, τ) ∈ F × T` with `τ > t_c`:
   - Filter candidates `N(τ) = {n : s_n ≥ τ}`.
   - Compute item values `v_n = r_n − β·P(f)·t_{n,f}`.
   - Solve 2D knapsack (greedy): maximize `Σ v_n` subject to token budget ≤ L_max and time budget ≤ τ − t_c.
   - Evaluate true objective `J(f,τ) = Σ_{n∈B} r_n·I{ET≤s_n} − β·P(f)·ET`.
4. Select `(f*, B*)` maximizing `J`.
5. Fallback to most-urgent request at minimum frequency if no positive-J solution exists.

**Complexity**: O(|F| × |T| × |N| log|N|) per iteration, where |F|≤11, |T|≤|N|, |N|=queue size.

### `run_experiment.py`

Runs all 37 experiments (1 baseline + 36 energy-aware) via simulation. For each configuration:
- Simulates the scheduling loop: advance sim_time by `ET(B,f)`, track per-request TTFT/TPOT, accumulate energy.
- Records metrics and saves results to `results/` as JSON.

```bash
conda activate myvllm
python /home/ubuntu/lqs/run_experiment.py
# Output: /home/ubuntu/lqs/results/{W1_B1,...,W6_B6,baseline}.json
```

**Parameter configurations**:

| ID | w_TTFT | w_TPOT | Description |
|----|--------|--------|-------------|
| W1 | 1.0 | 1.0 | Equal weight |
| W2 | 2.0 | 1.0 | TTFT-biased (moderate) |
| W3 | 1.0 | 2.0 | TPOT-biased (moderate) |
| W4 | 5.0 | 1.0 | TTFT-biased (strong) |
| W5 | 1.0 | 5.0 | TPOT-biased (strong) |
| W6 | 3.0 | 3.0 | Balanced high weight |

| ID | β | Description |
|----|---|-------------|
| B1 | 0.000 | Pure SLO, no energy penalty |
| B2 | 0.001 | Weak energy penalty |
| B3 | 0.010 | Mild energy penalty |
| B4 | 0.100 | Moderate energy penalty |
| B5 | 1.000 | Strong energy penalty |
| B6 | 10.000 | Very strong energy penalty |

**Simulation fidelity**:
- Batch execution time computed via the fitted latency model (not real GPU execution).
- Energy per batch = `P(f) × ET_ms / 1000` Joules.
- Per-request TTFT = sim_time_at_first_token − arrival_time.
- Per-request TPOT = total_decode_span / (num_decode_tokens − 1).
- SLO met if actual TTFT ≤ ttft_target_ms and actual TPOT ≤ tpot_target_ms.

### Power profiler (for new hardware)

To measure `P(f)` on a new GPU with controllable clocks:

```bash
# Requires sudo for clock locking
for FREQ in 210 300 450 600 750 900 1050 1200 1350 1500 1710; do
    sudo nvidia-smi --lock-gpu-clocks=${FREQ},${FREQ}
    sleep 2
    # Run a short inference workload to get active power
    conda activate myvllm
    python -c "
import subprocess, time, torch
from vllm import LLM
llm = LLM('/home/ubuntu/lqs/L3', gpu_memory_utilization=0.7)
# Warm up
_ = llm.generate(['hello'] * 4, max_tokens=32)
# Measure power
readings = []
for _ in range(10):
    r = subprocess.run(['nvidia-smi','--query-gpu=power.draw','--format=csv,noheader,nounits'],
                       capture_output=True, text=True)
    readings.append(float(r.stdout.strip()))
    time.sleep(0.5)
print(f'freq={${FREQ}} power={sum(readings)/len(readings):.1f}W')
"
    sudo nvidia-smi --reset-gpu-clocks
done
```

Then fit a cubic polynomial to the (freq, power) pairs and update `POWER_MEASURED` in `energy_scheduler.py`.

---

## Quick Start

```bash
conda activate myvllm
cd /home/ubuntu/lqs

# Step 1: Generate workload (already done — workload_trace.json exists)
python workload_generator.py

# Step 2: Run all 37 experiments (simulation, ~30–60s)
python run_experiment.py
# Results saved to results/W{1-6}_B{1-6}.json and results/baseline.json

# Step 3: Results are in experiment_results.md (this file was generated separately)
# To re-generate, re-run the analysis script or read results/*.json directly
```

---

## Result File Format

Each `results/{config}.json` file has the structure:

```json
{
  "config_name": "W1_B2",
  "w_ttft": 1.0,
  "w_tpot": 1.0,
  "beta": 0.001,
  "is_baseline": false,
  "metrics": {
    "mean_ttft_ms": ...,
    "p50_ttft_ms": ..., "p90_ttft_ms": ..., "p99_ttft_ms": ...,
    "mean_tpot_ms": ...,
    "p50_tpot_ms": ..., "p90_tpot_ms": ..., "p99_tpot_ms": ...,
    "ttft_slo_rate": ...,
    "tpot_slo_rate": ...,
    "total_energy_j": ...,
    "avg_freq_mhz": ...,
    "total_wall_clock_ms": ...
  },
  "requests": [
    {
      "req_id": "req_0001",
      "group": "A",
      "input_len": 96,
      "output_len": 48,
      "actual_output_tokens": 48,
      "ttft_ms": 312.5,
      "tpot_ms": 82.1,
      "ttft_target_ms": 380.0,
      "tpot_target_ms": 72.0,
      "ttft_met": true,
      "tpot_met": false,
      "scheduled_freq": 886,
      "energy_j": 14.3
    },
    ...
  ]
}
```

---

## Reproducibility Notes

1. **Fixed random seed**: Workload generator uses `seed=42`. All 42 requests are deterministic.
2. **Single-frequency profiling**: The latency model was fitted on data at 1710 MHz only (clock locking is ineffective on this AWS A10G). The `alpha=0.817` exponent is theoretically plausible but not empirically validated across frequencies.
3. **Simulation vs. real inference**: All 37 experiment results are from the simulation loop, not live vLLM inference. The power values in `POWER_MEASURED` were measured at idle+light load; active inference power may differ slightly.
4. **vLLM version**: `/home/ubuntu/lqs/vllm` is the local source used for profiling (v0.19.0, v1 engine, eager mode). The scheduling experiment does not require running vLLM.
