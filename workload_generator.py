"""
Workload generator for energy-aware scheduling experiments.

Generates a trace of requests with diverse SLO requirements.
Uses a fixed random seed for reproducibility.
"""

import random
import json
import math
from dataclasses import dataclass, asdict
from typing import List


@dataclass
class RequestSpec:
    """Specification of a single request."""
    req_id: str
    group: str
    input_len: int
    output_len: int
    ttft_target_ms: float   # TTFT SLO target
    tpot_target_ms: float   # TPOT SLO target (per-token)
    arrival_time_s: float   # Relative arrival time in seconds


def generate_workload(
    seed: int = 42,
    scale: float = 1.0,    # scale factor for request counts
    mean_interarrival_ms: float = 300.0,  # mean inter-arrival interval
) -> List[RequestSpec]:
    """
    Generate a workload trace with diverse SLO requirements.

    Groups:
    A: Short input, tight TTFT
    B: Medium input, medium TTFT
    C: Medium input, relaxed TTFT
    D: Long input, relaxed TTFT
    E: Very long input, very relaxed TTFT
    F: Variable (stress test)
    """
    rng = random.Random(seed)

    # Request counts (scaled down from 100-200 to ~30-50 for faster experiments)
    group_configs = {
        'A': {
            'count': (8, 12),
            'input_len': (64, 128),
            'output_len': (32, 64),
            'ttft_ms': (200, 500),
            'tpot_ms': (50, 100),
        },
        'B': {
            'count': (5, 8),
            'input_len': (256, 512),
            'output_len': (64, 128),
            'ttft_ms': (500, 1500),
            'tpot_ms': (50, 150),
        },
        'C': {
            'count': (6, 10),
            'input_len': (64, 256),
            'output_len': (32, 128),
            'ttft_ms': (1000, 3000),
            'tpot_ms': (100, 300),
        },
        'D': {
            'count': (4, 8),
            'input_len': (512, 1024),
            'output_len': (64, 256),
            'ttft_ms': (2000, 5000),
            'tpot_ms': (150, 400),
        },
        'E': {
            'count': (5, 8),
            'input_len': (128, 512),
            'output_len': (64, 256),
            'ttft_ms': (5000, 15000),
            'tpot_ms': (300, 1000),
        },
        'F': {
            'count': (3, 5),
            'input_len': (32, 512),
            'output_len': (32, 256),
            'ttft_ms': (100, 20000),
            'tpot_ms': (30, 2000),
        },
    }

    requests = []
    req_counter = 0

    for group, cfg in group_configs.items():
        n = rng.randint(*cfg['count'])
        n = max(1, int(n * scale))
        for _ in range(n):
            input_len = rng.randint(*cfg['input_len'])
            output_len = rng.randint(*cfg['output_len'])
            ttft_ms = rng.uniform(*cfg['ttft_ms'])
            tpot_ms = rng.uniform(*cfg['tpot_ms'])

            req = RequestSpec(
                req_id=f"req_{req_counter:04d}",
                group=group,
                input_len=input_len,
                output_len=output_len,
                ttft_target_ms=ttft_ms,
                tpot_target_ms=tpot_ms,
                arrival_time_s=0.0,  # will be filled in
            )
            requests.append(req)
            req_counter += 1

    # Assign Poisson arrival times (shuffled across groups)
    rng.shuffle(requests)
    t = 0.0
    for req in requests:
        # Poisson: exponential inter-arrivals
        interarrival = rng.expovariate(1.0 / (mean_interarrival_ms / 1000.0))
        t += interarrival
        req.arrival_time_s = t

    # Sort by arrival time
    requests.sort(key=lambda r: r.arrival_time_s)

    return requests


def save_workload(requests: List[RequestSpec], path: str):
    """Save workload to JSON file."""
    with open(path, 'w') as f:
        json.dump([asdict(r) for r in requests], f, indent=2)
    print(f"Saved {len(requests)} requests to {path}")


def load_workload(path: str) -> List[RequestSpec]:
    """Load workload from JSON file."""
    with open(path) as f:
        data = json.load(f)
    return [RequestSpec(**d) for d in data]


def print_workload_summary(requests: List[RequestSpec]):
    """Print summary statistics of the workload."""
    groups = {}
    for r in requests:
        if r.group not in groups:
            groups[r.group] = []
        groups[r.group].append(r)

    print(f"\nWorkload Summary: {len(requests)} total requests")
    print(f"Time span: {requests[0].arrival_time_s:.2f}s - {requests[-1].arrival_time_s:.2f}s")
    print(f"\n{'Group':<6} {'Count':<6} {'AvgInputLen':<12} {'AvgOutputLen':<13} {'AvgTTFT(ms)':<12} {'AvgTPOT(ms)':<12}")
    print("-" * 65)

    for group in sorted(groups.keys()):
        reqs = groups[group]
        avg_il = sum(r.input_len for r in reqs) / len(reqs)
        avg_ol = sum(r.output_len for r in reqs) / len(reqs)
        avg_ttft = sum(r.ttft_target_ms for r in reqs) / len(reqs)
        avg_tpot = sum(r.tpot_target_ms for r in reqs) / len(reqs)
        print(f"{group:<6} {len(reqs):<6} {avg_il:<12.0f} {avg_ol:<13.0f} {avg_ttft:<12.0f} {avg_tpot:<12.0f}")


if __name__ == '__main__':
    requests = generate_workload(seed=42)
    print_workload_summary(requests)
    save_workload(requests, '/home/ubuntu/lqs/workload_trace.json')
