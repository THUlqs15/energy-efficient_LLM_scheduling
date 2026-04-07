"""
Main experiment runner for Energy-Aware Batch Scheduling.

Runs 37 configurations (1 baseline + 36 energy-aware) and collects metrics.
Uses simulation based on the fitted latency model.

The simulation faithfully implements the scheduling algorithm:
- At each scheduling step, select batch B and frequency f
- Execute batch and advance simulation time by ET(B,f)
- Track TTFT (prefill completion) and TPOT (decode rate) per request
"""

import os
import sys
import time
import json
import math
import random
import subprocess
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict, field

LQS_DIR = '/home/ubuntu/lqs'
if LQS_DIR not in sys.path:
    sys.path.insert(0, LQS_DIR)

from workload_generator import RequestSpec, load_workload
from energy_scheduler import (
    EnergyAwareScheduler, SchedulingRequest, power_at_freq,
    T_C, SUPPORTED_FREQS, prefill_time, decode_time
)


MODEL_PATH = '/home/ubuntu/lqs/L3'
WORKLOAD_PATH = '/home/ubuntu/lqs/workload_trace.json'
RESULTS_DIR = '/home/ubuntu/lqs/results'

L_MAX = 8192   # max tokens per batch

# Experiment configurations
W_CONFIGS = [
    ('W1', 1.0, 1.0),
    ('W2', 2.0, 1.0),
    ('W3', 1.0, 2.0),
    ('W4', 5.0, 1.0),
    ('W5', 1.0, 5.0),
    ('W6', 3.0, 3.0),
]

B_CONFIGS = [
    ('B1', 0.0),
    ('B2', 0.001),
    ('B3', 0.01),
    ('B4', 0.1),
    ('B5', 1.0),
    ('B6', 10.0),
]


@dataclass
class RequestResult:
    """Result for a single request."""
    req_id: str
    group: str
    input_len: int
    output_len: int
    actual_output_tokens: int
    ttft_ms: float
    tpot_ms: float
    ttft_target_ms: float
    tpot_target_ms: float
    ttft_met: bool
    tpot_met: bool
    scheduled_freq: int
    energy_j: float


@dataclass
class ExperimentResult:
    """Results for a full experiment run."""
    config_name: str
    w_ttft: float
    w_tpot: float
    beta: float
    is_baseline: bool
    requests: List[RequestResult]
    total_wall_clock_ms: float
    avg_freq_mhz: float
    total_energy_j: float
    mean_ttft_ms: float = 0.0
    p50_ttft_ms: float = 0.0
    p90_ttft_ms: float = 0.0
    p99_ttft_ms: float = 0.0
    mean_tpot_ms: float = 0.0
    p50_tpot_ms: float = 0.0
    p90_tpot_ms: float = 0.0
    p99_tpot_ms: float = 0.0
    ttft_slo_rate: float = 0.0
    tpot_slo_rate: float = 0.0

    def compute_metrics(self):
        if not self.requests:
            return
        ttfts = sorted(r.ttft_ms for r in self.requests)
        tpots = sorted(r.tpot_ms for r in self.requests if r.actual_output_tokens > 1)
        self.mean_ttft_ms = sum(ttfts) / len(ttfts)
        self.p50_ttft_ms = _percentile(ttfts, 50)
        self.p90_ttft_ms = _percentile(ttfts, 90)
        self.p99_ttft_ms = _percentile(ttfts, 99)
        if tpots:
            self.mean_tpot_ms = sum(tpots) / len(tpots)
            self.p50_tpot_ms = _percentile(tpots, 50)
            self.p90_tpot_ms = _percentile(tpots, 90)
            self.p99_tpot_ms = _percentile(tpots, 99)
        n = len(self.requests)
        self.ttft_slo_rate = 100.0 * sum(1 for r in self.requests if r.ttft_met) / n
        self.tpot_slo_rate = 100.0 * sum(1 for r in self.requests if r.tpot_met) / n


def _percentile(lst: List[float], p: float) -> float:
    if not lst:
        return 0.0
    idx = (p / 100.0) * (len(lst) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(lst) - 1)
    return lst[lo] * (1 - (idx - lo)) + lst[hi] * (idx - lo)


class RequestState:
    """Mutable state of a request during simulation."""
    def __init__(self, spec: RequestSpec):
        self.spec = spec
        self.status = 'pending'      # pending -> prefilling -> decoding -> done
        self.tokens_generated = 0
        self.ttft_time_s: Optional[float] = None   # sim time when first token generated
        self.last_token_time_s: Optional[float] = None
        self.first_scheduled_freq: Optional[int] = None
        self.total_energy_j = 0.0
        self.decode_token_times: List[float] = []  # sim time for each decode token


def simulate_run(
    requests: List[RequestSpec],
    scheduler: Optional[EnergyAwareScheduler],
    is_baseline: bool,
    config_name: str,
    w_ttft: float = 1.0,
    w_tpot: float = 1.0,
    beta: float = 0.0,
) -> ExperimentResult:
    """
    Simulate a scheduling run using the fitted latency model.

    Each scheduling iteration:
    1. Select batch B and frequency f
    2. ET = T_c + sum of per-request times
    3. Advance sim_time by ET/1000 seconds
    4. Update request states (TTFT, tokens generated)
    5. Record energy = P(f) * ET/1000

    Key approximation: for decode requests, we schedule ALL pending requests
    simultaneously (as vLLM does in continuous batching). Each decode step
    produces exactly 1 token per selected decode request.

    For efficiency, we process multiple decode tokens per "simulation step"
    when no prefill requests are pending.
    """
    # Initialize state
    states = {r.req_id: RequestState(r) for r in requests}
    sorted_arrivals = sorted(requests, key=lambda r: r.arrival_time_s)

    sim_time = 0.0  # seconds
    pending_idx = 0
    waiting_queue: List[RequestSpec] = []    # prefill pending
    running_queue: List[RequestSpec] = []    # decoding
    completed: List[RequestSpec] = []
    completed_ids: set = set()

    freq_history: List[float] = []
    energy_history: List[float] = []

    iteration = 0
    warmup_done = False

    max_iters = 50000  # safety limit

    while (pending_idx < len(sorted_arrivals) or waiting_queue or running_queue) and iteration < max_iters:
        # Admit newly-arrived requests
        while pending_idx < len(sorted_arrivals):
            r = sorted_arrivals[pending_idx]
            if r.arrival_time_s <= sim_time:
                waiting_queue.append(r)
                pending_idx += 1
            else:
                break

        if not waiting_queue and not running_queue:
            # Jump to next arrival
            if pending_idx < len(sorted_arrivals):
                sim_time = sorted_arrivals[pending_idx].arrival_time_s
                continue
            break

        # Build SchedulingRequest objects
        sched_waiting = []
        for r in waiting_queue:
            st = states[r.req_id]
            sched_waiting.append(SchedulingRequest(
                req_id=r.req_id,
                is_prefill=True,
                input_len=r.input_len,
                kv_len=0,
                w_ttft=w_ttft,
                w_tpot=w_tpot,
                ttft_deadline=r.ttft_target_ms,
                tpot_deadline=r.tpot_target_ms,
                arrival_time=r.arrival_time_s,
                last_token_time=sim_time,
            ))

        sched_running = []
        for r in running_queue:
            st = states[r.req_id]
            kv_len = r.input_len + st.tokens_generated
            sched_running.append(SchedulingRequest(
                req_id=r.req_id,
                is_prefill=False,
                input_len=1,
                kv_len=kv_len,
                w_ttft=w_ttft,
                w_tpot=w_tpot,
                ttft_deadline=r.ttft_target_ms,
                tpot_deadline=r.tpot_target_ms,
                arrival_time=r.arrival_time_s,
                last_token_time=st.last_token_time_s or sim_time,
            ))

        # Select batch and frequency
        if is_baseline:
            freq = SUPPORTED_FREQS[-1]  # 1710 MHz
            selected_sched = []
            total_tokens = 0

            # Include all decode requests (they use 1 token each)
            for sr in sched_running:
                if total_tokens + 1 <= L_MAX:
                    selected_sched.append(sr)
                    total_tokens += 1

            # Add prefill requests FCFS until budget exhausted
            for sr in sorted(sched_waiting, key=lambda x: x.arrival_time):
                if total_tokens + sr.input_len <= L_MAX:
                    selected_sched.append(sr)
                    total_tokens += sr.input_len
                # Don't break - chunked prefill could fit shorter ones

        else:
            selected_sched, freq = scheduler.schedule(sched_waiting, sched_running, sim_time)

        if not selected_sched:
            # Nothing scheduled - try jumping to next arrival
            if pending_idx < len(sorted_arrivals):
                sim_time = sorted_arrivals[pending_idx].arrival_time_s
            elif running_queue:
                # Force a small step
                sim_time += 0.01
            else:
                break
            continue

        # Compute batch execution time
        ET_ms = T_C
        for sr in selected_sched:
            if sr.is_prefill:
                ET_ms += prefill_time(sr.input_len, sr.kv_len, freq)
            else:
                ET_ms += decode_time(sr.kv_len, sr.input_len, freq)
        ET_s = ET_ms / 1000.0

        # Energy for this batch
        batch_energy_j = power_at_freq(freq) * ET_s
        n_selected = len(selected_sched)

        # Record
        if iteration >= 2:  # skip warmup iterations
            freq_history.append(freq)
            energy_history.append(batch_energy_j)

        # Update request states
        new_completed_ids = set()

        for sr in selected_sched:
            r_spec = states[sr.req_id].spec
            st = states[sr.req_id]
            per_req_energy = batch_energy_j / n_selected

            if sr.is_prefill:
                # First token generated
                st.ttft_time_s = sim_time + ET_s
                st.last_token_time_s = sim_time + ET_s
                st.tokens_generated = 1
                st.status = 'decoding'
                if st.first_scheduled_freq is None:
                    st.first_scheduled_freq = freq
                st.total_energy_j += per_req_energy
                st.decode_token_times = [sim_time + ET_s]

                # Move to running queue
                waiting_queue = [x for x in waiting_queue if x.req_id != sr.req_id]
                running_queue.append(r_spec)

            else:
                # One more decode token
                st.tokens_generated += 1
                st.last_token_time_s = sim_time + ET_s
                st.total_energy_j += per_req_energy
                st.decode_token_times.append(sim_time + ET_s)

                # Check completion
                if st.tokens_generated >= r_spec.output_len:
                    st.status = 'done'
                    new_completed_ids.add(sr.req_id)

        # Remove completed from running queue
        if new_completed_ids:
            running_queue = [r for r in running_queue if r.req_id not in new_completed_ids]
            for rid in new_completed_ids:
                completed.append(states[rid].spec)
                completed_ids.add(rid)

        sim_time += ET_s
        iteration += 1

    # Collect results for all requests
    results = []
    for r in requests:
        st = states[r.req_id]

        if st.ttft_time_s is None:
            # Never got first token - assign a very large TTFT
            ttft_ms = (sim_time - r.arrival_time_s) * 1000.0 + 99999.0
            tpot_ms = 99999.0
            actual_tokens = 0
        else:
            ttft_ms = (st.ttft_time_s - r.arrival_time_s) * 1000.0

            if st.tokens_generated > 1 and len(st.decode_token_times) > 1:
                # TPOT = total decode time / (tokens - 1)
                decode_duration_ms = (st.decode_token_times[-1] - st.decode_token_times[0]) * 1000.0
                tpot_ms = decode_duration_ms / (len(st.decode_token_times) - 1) if decode_duration_ms > 0 else r.tpot_target_ms / 2
            else:
                # Only 1 token generated - use model time as proxy
                tpot_ms = decode_time(r.input_len + 1, 1, st.first_scheduled_freq or SUPPORTED_FREQS[-1])

            actual_tokens = st.tokens_generated

        ttft_met = ttft_ms <= r.ttft_target_ms
        tpot_met = tpot_ms <= r.tpot_target_ms

        results.append(RequestResult(
            req_id=r.req_id,
            group=r.group,
            input_len=r.input_len,
            output_len=r.output_len,
            actual_output_tokens=actual_tokens,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            ttft_target_ms=r.ttft_target_ms,
            tpot_target_ms=r.tpot_target_ms,
            ttft_met=ttft_met,
            tpot_met=tpot_met,
            scheduled_freq=st.first_scheduled_freq or SUPPORTED_FREQS[-1],
            energy_j=st.total_energy_j,
        ))

    avg_freq = sum(freq_history) / len(freq_history) if freq_history else SUPPORTED_FREQS[-1]
    total_energy = sum(energy_history)
    total_sim_time_ms = sim_time * 1000.0

    exp_result = ExperimentResult(
        config_name=config_name,
        w_ttft=w_ttft,
        w_tpot=w_tpot,
        beta=beta,
        is_baseline=is_baseline,
        requests=results,
        total_wall_clock_ms=total_sim_time_ms,
        avg_freq_mhz=avg_freq,
        total_energy_j=total_energy,
    )
    exp_result.compute_metrics()
    return exp_result


def run_all_experiments(workload: List[RequestSpec]) -> Dict:
    """Run all 37 experiments and return results."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}

    print("\n" + "=" * 60)
    print("Running BASELINE experiment (FCFS, max freq)")
    print("=" * 60)

    baseline_result = simulate_run(
        requests=workload,
        scheduler=None,
        is_baseline=True,
        config_name='baseline',
        w_ttft=1.0,
        w_tpot=1.0,
        beta=0.0,
    )
    all_results['baseline'] = baseline_result
    _print_result(baseline_result)
    _save_result(baseline_result, os.path.join(RESULTS_DIR, 'baseline.json'))

    exp_num = 1
    for w_name, w_ttft, w_tpot in W_CONFIGS:
        for b_name, beta in B_CONFIGS:
            config_name = f"{w_name}_{b_name}"
            print(f"\n[{exp_num}/36] {config_name}: w_TTFT={w_ttft}, w_TPOT={w_tpot}, beta={beta}")

            scheduler = EnergyAwareScheduler(
                beta=beta,
                w_ttft=w_ttft,
                w_tpot=w_tpot,
            )

            result = simulate_run(
                requests=workload,
                scheduler=scheduler,
                is_baseline=False,
                config_name=config_name,
                w_ttft=w_ttft,
                w_tpot=w_tpot,
                beta=beta,
            )

            all_results[config_name] = result
            _print_result(result)
            _save_result(result, os.path.join(RESULTS_DIR, f'{config_name}.json'))
            exp_num += 1

    return all_results


def _print_result(result: ExperimentResult):
    print(f"  Requests: {len(result.requests)}, SimTime: {result.total_wall_clock_ms/1000:.1f}s")
    print(f"  TTFT: mean={result.mean_ttft_ms:.0f}ms P90={result.p90_ttft_ms:.0f}ms SLO={result.ttft_slo_rate:.1f}%")
    print(f"  TPOT: mean={result.mean_tpot_ms:.0f}ms P90={result.p90_tpot_ms:.0f}ms SLO={result.tpot_slo_rate:.1f}%")
    print(f"  Energy={result.total_energy_j:.1f}J AvgFreq={result.avg_freq_mhz:.0f}MHz")


def _save_result(result: ExperimentResult, path: str):
    data = {
        'config_name': result.config_name,
        'w_ttft': result.w_ttft,
        'w_tpot': result.w_tpot,
        'beta': result.beta,
        'is_baseline': result.is_baseline,
        'metrics': {
            'mean_ttft_ms': result.mean_ttft_ms,
            'p50_ttft_ms': result.p50_ttft_ms,
            'p90_ttft_ms': result.p90_ttft_ms,
            'p99_ttft_ms': result.p99_ttft_ms,
            'mean_tpot_ms': result.mean_tpot_ms,
            'p50_tpot_ms': result.p50_tpot_ms,
            'p90_tpot_ms': result.p90_tpot_ms,
            'p99_tpot_ms': result.p99_tpot_ms,
            'ttft_slo_rate': result.ttft_slo_rate,
            'tpot_slo_rate': result.tpot_slo_rate,
            'total_energy_j': result.total_energy_j,
            'avg_freq_mhz': result.avg_freq_mhz,
            'total_wall_clock_ms': result.total_wall_clock_ms,
        },
        'requests': [asdict(r) for r in result.requests],
    }
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_result(path: str) -> ExperimentResult:
    with open(path) as f:
        data = json.load(f)
    metrics = data['metrics']
    requests = [RequestResult(**r) for r in data['requests']]
    return ExperimentResult(
        config_name=data['config_name'],
        w_ttft=data['w_ttft'],
        w_tpot=data['w_tpot'],
        beta=data['beta'],
        is_baseline=data['is_baseline'],
        requests=requests,
        total_wall_clock_ms=metrics['total_wall_clock_ms'],
        avg_freq_mhz=metrics['avg_freq_mhz'],
        total_energy_j=metrics['total_energy_j'],
        mean_ttft_ms=metrics['mean_ttft_ms'],
        p50_ttft_ms=metrics['p50_ttft_ms'],
        p90_ttft_ms=metrics['p90_ttft_ms'],
        p99_ttft_ms=metrics['p99_ttft_ms'],
        mean_tpot_ms=metrics['mean_tpot_ms'],
        p50_tpot_ms=metrics['p50_tpot_ms'],
        p90_tpot_ms=metrics['p90_tpot_ms'],
        p99_tpot_ms=metrics['p99_tpot_ms'],
        ttft_slo_rate=metrics['ttft_slo_rate'],
        tpot_slo_rate=metrics['tpot_slo_rate'],
    )


if __name__ == '__main__':
    print("Loading workload...")
    workload = load_workload(WORKLOAD_PATH)
    print(f"Loaded {len(workload)} requests")

    print("\nStarting 37 experiments...")
    t_start = time.time()
    results = run_all_experiments(workload)
    t_elapsed = time.time() - t_start

    print(f"\n\nAll experiments complete in {t_elapsed:.1f}s!")
    b = results['baseline']
    print(f"\nBaseline: TTFT={b.mean_ttft_ms:.0f}ms, TPOT={b.mean_tpot_ms:.0f}ms, "
          f"Energy={b.total_energy_j:.1f}J, TTFT_SLO={b.ttft_slo_rate:.1f}%")
