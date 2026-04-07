"""
Energy-Aware Batch Scheduling implementation for vLLM.
This module implements the energy-aware scheduling algorithm that selects
GPU frequency and batch composition to balance SLO adherence and energy.
"""

import math
import time
import subprocess
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field


# Pre-fitted latency model parameters
A_P = 6.974e-02   # prefill quadratic term
B_P = 0.0          # prefill cross term
C_P = 3.395e+02    # prefill linear term
A_D = 2.112e-01    # decode term
B_D = 4.822e+01    # decode constant term
ALPHA = 0.817      # decode frequency exponent
T_C = 57.05        # batch overhead (ms)

# L_max: maximum tokens in a batch
L_MAX = 8192  # typical vLLM default

# Power model parameters (fitted from profiling A10G)
# P(f) = p0 + p1*f + p2*f^2 (quadratic fit to measured data)
# Measured: f=1710->82.8W, f=1500->61.2W, f=1200->48.6W, f=900->46.9W, f=600->47.1W, f=210->45.6W
# Fit a polynomial to these measurements
POWER_MEASURED = {
    210: 45.6,
    600: 47.1,
    900: 46.9,
    1200: 48.6,
    1500: 61.2,
    1710: 82.8,
}

# Supported frequencies for scheduling (subset - use every 150 MHz step for tractability)
SUPPORTED_FREQS = [210, 360, 510, 660, 810, 960, 1110, 1260, 1410, 1560, 1710]


def fit_power_model():
    """Fit a cubic polynomial power model P(f) to measured data."""
    import numpy as np
    freqs = sorted(POWER_MEASURED.keys())
    powers = [POWER_MEASURED[f] for f in freqs]
    f_arr = [f / 1710.0 for f in freqs]
    # Cubic: P(f) = c0 + c1*f + c2*f^2 + c3*f^3
    A = np.vander(f_arr, 4)
    coeffs, _, _, _ = np.linalg.lstsq(A, powers, rcond=None)
    return coeffs.tolist()


# Pre-compute power model coefficients (highest degree first in Vandermonde)
_POWER_COEFFS = fit_power_model()


def power_at_freq(f_mhz: float) -> float:
    """Return estimated GPU power consumption (W) at given frequency."""
    f_norm = f_mhz / 1710.0
    # Vandermonde order: c0*f^3 + c1*f^2 + c2*f + c3
    p = sum(_POWER_COEFFS[i] * f_norm**(3-i) for i in range(4))
    # Clamp to reasonable range
    return max(40.0, min(300.0, p))


def prefill_time(input_len: int, kv_len: int, f_mhz: float) -> float:
    """Compute prefill processing time (ms) for a single request.

    Model: t = (a_p * l_q^2 + b_p * l_q * l_kv + c_p * l_q) / f_mhz
    where f_mhz is the actual GPU frequency in MHz (e.g., 1710).
    Result is in ms (model fitted on ms wall-clock data divided by MHz).
    """
    t = (A_P * input_len**2 + B_P * input_len * kv_len + C_P * input_len) / f_mhz
    return t  # ms


def decode_time(kv_len: int, input_len: int, f_mhz: float) -> float:
    """Compute decode processing time (ms) for a single request.

    Model: t = (a_d * l_kv + b_d * num_decode) / f_mhz^alpha
    where num_decode=1 for a single request, l_kv is KV cache length.
    Result is in ms.
    """
    t = (A_D * kv_len + B_D * 1) / (f_mhz ** ALPHA)
    return t  # ms


def batch_execution_time(requests_in_batch: list, f_mhz: float, is_prefill: list) -> float:
    """
    Compute total batch execution time ET(B, f) in ms.
    requests_in_batch: list of (input_len, kv_len) tuples
    is_prefill: list of booleans
    """
    total = T_C
    for (il, kl), pf in zip(requests_in_batch, is_prefill):
        if pf:
            total += prefill_time(il, kl, f_mhz)
        else:
            total += decode_time(kl, il, f_mhz)
    return total


@dataclass
class SchedulingRequest:
    """Represents a request at scheduling time."""
    req_id: str
    is_prefill: bool           # True if waiting (prefill), False if running (decode)
    input_len: int             # l_i (input tokens if prefill, =1 if decode)
    kv_len: int                # KV cache length

    # SLO parameters
    w_ttft: float              # weight for TTFT
    w_tpot: float              # weight for TPOT
    ttft_deadline: float       # TTFT target (ms)
    tpot_deadline: float       # TPOT target (ms)

    # Timing
    arrival_time: float        # wall-clock time of arrival
    last_token_time: float     # time of last generated token (for decode)

    @property
    def r_n(self) -> float:
        """Reward for scheduling this request."""
        if self.is_prefill:
            return self.w_ttft
        else:
            return self.w_tpot

    @property
    def deadline(self) -> float:
        """Deadline (TTFT for prefill, TPOT for decode) in ms."""
        if self.is_prefill:
            return self.ttft_deadline
        else:
            return self.tpot_deadline

    def slack(self, current_time: float) -> float:
        """
        Slack s_n = deadline - elapsed_time.
        Positive = time remaining before deadline.
        Negative = already past deadline.
        """
        if self.is_prefill:
            elapsed = (current_time - self.arrival_time) * 1000  # ms
        else:
            elapsed = (current_time - self.last_token_time) * 1000  # ms
        return self.deadline - elapsed

    def token_len(self) -> int:
        """l_{i,n}: 1 for decode, input_len for prefill."""
        if self.is_prefill:
            return self.input_len
        else:
            return 1

    def per_request_time(self, f_mhz: float) -> float:
        """t_{n,f}: processing time contribution."""
        if self.is_prefill:
            return prefill_time(self.input_len, self.kv_len, f_mhz)
        else:
            return decode_time(self.kv_len, self.input_len, f_mhz)


class EnergyAwareScheduler:
    """
    Energy-aware batch scheduler.

    At each iteration, selects the batch B and frequency f to maximize:
    J(B, f) = sum_{n in B} r_n * I{ET(B,f) <= s_n} - beta * P(f) * ET(B,f)
    """

    def __init__(
        self,
        beta: float = 0.01,
        w_ttft: float = 1.0,
        w_tpot: float = 1.0,
        l_max: int = L_MAX,
        supported_freqs: Optional[List[int]] = None,
        freq_subset_size: int = 5,  # use every N-th frequency for tractability
    ):
        self.beta = beta
        self.w_ttft = w_ttft
        self.w_tpot = w_tpot
        self.l_max = l_max

        if supported_freqs is None:
            self.supported_freqs = SUPPORTED_FREQS
        else:
            self.supported_freqs = supported_freqs

        self._last_freq = max(self.supported_freqs)

    def schedule(
        self,
        waiting: List[SchedulingRequest],   # prefill requests
        running: List[SchedulingRequest],    # decode requests
        current_time: float,                 # current wall-clock time (seconds)
    ) -> Tuple[List[SchedulingRequest], int]:
        """
        Select the best batch and frequency.
        Returns (selected_requests, frequency_mhz).
        """
        # Combine all requests
        all_requests = waiting + running
        if not all_requests:
            return [], self._last_freq

        # Compute slack for each request
        slacks = {r.req_id: r.slack(current_time) for r in all_requests}

        # Threshold set T = {s_n for all n}
        thresholds = sorted(set(slacks.values()), reverse=True)

        best_J = float('-inf')
        best_batch = []
        best_freq = max(self.supported_freqs)
        # Tie-breaking: prefer higher frequency (faster execution, better for future)
        # when beta is small; lower freq when beta is large (energy savings)
        best_ET = float('inf')

        for f in self.supported_freqs:
            for tau in thresholds:
                if tau - T_C <= 0:
                    continue

                # N(tau) = requests with slack >= tau
                eligible = [r for r in all_requests if slacks[r.req_id] >= tau]
                if not eligible:
                    continue

                time_budget = tau - T_C  # available time after overhead

                # Compute per-request values and times at this frequency
                # t_nf is in ms from model; convert to seconds for energy calc
                # Energy: P(W) * t(s) = J; beta has units 1/J for dimensionless objective
                items = []
                for r in eligible:
                    t_nf_ms = r.per_request_time(f)
                    t_nf_s = t_nf_ms / 1000.0
                    val = r.r_n - self.beta * power_at_freq(f) * t_nf_s
                    items.append((r, val, r.token_len(), t_nf_ms))

                # Filter out negative-value items
                items = [(r, v, l, t) for r, v, l, t in items if v > 0]
                if not items:
                    continue

                # Greedy 2D knapsack: sort by value / (token_len + time + eps)
                items.sort(key=lambda x: x[1] / (x[2] + x[3] + 1e-9), reverse=True)

                batch = []
                total_tokens = 0
                total_time = 0.0

                for r, v, l, t in items:
                    if total_tokens + l <= self.l_max and total_time + t <= time_budget:
                        batch.append(r)
                        total_tokens += l
                        total_time += t

                if not batch:
                    continue

                # Compute true objective
                # ET in ms (for comparison with slacks); energy uses ET in seconds
                ET = T_C + total_time  # ms
                ET_s = ET / 1000.0     # seconds
                J = 0.0
                for r in batch:
                    s_n = slacks[r.req_id]
                    J += r.r_n * (1 if ET <= s_n else 0)
                J -= self.beta * power_at_freq(f) * ET_s

                # Accept if strictly better, or tied J with better ET
                if J > best_J or (abs(J - best_J) < 1e-9 and ET < best_ET):
                    best_J = J
                    best_batch = batch
                    best_freq = f
                    best_ET = ET

        # Fallback: if no positive J found, schedule most urgent request at max freq
        # (spec says min freq, but max freq ensures deadlines can still be met)
        if best_J <= float('-inf') or not best_batch:
            if all_requests:
                # Most urgent = smallest slack (or most negative)
                most_urgent = min(all_requests, key=lambda r: slacks[r.req_id])
                best_batch = [most_urgent]
                # Spec says min freq for fallback
                best_freq = min(self.supported_freqs)

        self._last_freq = best_freq
        return best_batch, best_freq


def set_gpu_frequency(f_mhz: int) -> bool:
    """Set GPU frequency using nvidia-smi. Returns True if successful."""
    try:
        result = subprocess.run(
            ['sudo', 'nvidia-smi', '-ac', f'6251,{f_mhz}'],
            capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False


def get_current_power() -> float:
    """Get current GPU power draw in Watts."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=power.draw', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=3
        )
        return float(result.stdout.strip().split()[0])
    except Exception:
        return 60.0  # fallback


if __name__ == '__main__':
    # Quick test
    print("Power model coefficients:", _POWER_COEFFS)
    for f in [210, 600, 900, 1200, 1500, 1710]:
        print(f"  f={f} MHz -> P={power_at_freq(f):.1f} W")

    # Test scheduling
    import time
    t0 = time.time() - 0.1  # simulate 100ms ago

    reqs = [
        SchedulingRequest("r1", True, 128, 0, 1.0, 1.0, 500.0, 100.0, t0, t0),
        SchedulingRequest("r2", False, 1, 256, 1.0, 1.0, 500.0, 100.0, t0 - 1, time.time() - 0.05),
    ]

    scheduler = EnergyAwareScheduler(beta=0.01)
    batch, freq = scheduler.schedule([reqs[0]], [reqs[1]], time.time())
    print(f"\nScheduled {len(batch)} requests at {freq} MHz")
    for r in batch:
        print(f"  {r.req_id}: {'prefill' if r.is_prefill else 'decode'}, slack={r.slack(time.time()):.1f}ms")
