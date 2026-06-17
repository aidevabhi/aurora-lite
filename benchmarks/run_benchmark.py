"""
Benchmark: Static vs Aurora-Lite Adaptive Speculative Decoding

Runs two experiments back to back:
  1. Static draft model (no RL updates) across a domain shift
  2. Aurora-Lite (with async RL updates) across the same domain shift

Saves a comparison plot to results/benchmark.png
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import random
import threading
import matplotlib.pyplot as plt

from models import DraftModel, VerifierModel
from core import speculative_decode_step, acceptance_rate, DataBuffer
from training import RLTrainer, AsyncUpdater
from simulation import DomainShiftSchedule
from config import GAMMA, DOMAIN_SHIFT_EVERY, RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)

N_REQUESTS = 2000       # keep short for CPU; scale up for Mac with more RAM
LOG_EVERY = 20
SHIFT_EVERY = 500       # shift domain at 500 requests for a shorter benchmark


def run_experiment(use_aurora: bool, n_requests: int, shift_every: int):
    """
    Run one experiment and return list of (request_idx, acceptance_rate, domain).
    use_aurora=True enables async RL updates; False is static baseline.
    """
    label = "Aurora-Lite" if use_aurora else "Static"
    print(f"\n--- Running {label} experiment ({n_requests} requests) ---")

    draft = DraftModel()
    verifier = VerifierModel()
    buffer = DataBuffer()
    schedule = DomainShiftSchedule(shift_every=shift_every)
    log = []
    window = []

    if use_aurora:
        trainer = RLTrainer(draft)
        updater = AsyncUpdater(draft, buffer, trainer)
        updater.start()

    start_time = time.time()

    for idx in range(n_requests):
        prompt, domain = schedule.get_prompt(idx)

        try:
            trace = speculative_decode_step(prompt, draft, verifier, gamma=GAMMA)
            rate = acceptance_rate(trace)
            buffer.push(trace)
            window.append(rate)
            if len(window) > LOG_EVERY:
                window.pop(0)

            if idx % LOG_EVERY == 0:
                smoothed = sum(window) / len(window)
                log.append((idx, round(smoothed * 100, 2), domain))
                elapsed = time.time() - start_time
                print(
                    f"  [{label}] req={idx:4d} | domain={domain:8s} | "
                    f"acc={smoothed*100:.1f}% | elapsed={elapsed:.1f}s"
                )
        except Exception as e:
            print(f"  [{label}] error at {idx}: {e}")

    if use_aurora:
        updater.stop()

    return log


def plot_results(static_log, aurora_log, shift_every: int):
    fig, ax = plt.subplots(figsize=(12, 5))

    # Static baseline
    s_x = [r[0] for r in static_log]
    s_y = [r[1] for r in static_log]
    ax.plot(s_x, s_y, color="#ef5350", linewidth=2, linestyle="--", label="Static (no RL updates)", alpha=0.8)

    # Aurora adaptive
    a_x = [r[0] for r in aurora_log]
    a_y = [r[1] for r in aurora_log]
    ax.plot(a_x, a_y, color="#42a5f5", linewidth=2.5, label="Aurora-Lite (adaptive RL)", alpha=0.9)

    # Domain shift markers
    max_req = max(max(s_x), max(a_x))
    for sp in range(shift_every, max_req, shift_every):
        ax.axvline(x=sp, color="gray", linestyle=":", alpha=0.6, linewidth=1)
        ax.text(sp + 10, 5, "shift", fontsize=8, color="gray")

    ax.set_title(
        "Aurora-Lite vs Static Draft Model\nAcceptance Rate After Domain Shift",
        fontsize=13,
    )
    ax.set_xlabel("Number of Requests")
    ax.set_ylabel("Acceptance Rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "benchmark.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")

    # Also save raw data
    json_path = os.path.join(RESULTS_DIR, "benchmark_data.json")
    with open(json_path, "w") as f:
        json.dump({"static": static_log, "aurora": aurora_log}, f, indent=2)
    print(f"Raw data saved to {json_path}")

    return out_path


if __name__ == "__main__":
    print("Aurora-Lite Benchmark")
    print("=" * 50)
    print(f"Requests: {N_REQUESTS} | Domain shift every: {SHIFT_EVERY} requests")
    print("This will take several minutes on CPU. Grab a coffee.")

    static_log = run_experiment(use_aurora=False, n_requests=N_REQUESTS, shift_every=SHIFT_EVERY)
    aurora_log = run_experiment(use_aurora=True, n_requests=N_REQUESTS, shift_every=SHIFT_EVERY)

    plot_results(static_log, aurora_log, shift_every=SHIFT_EVERY)
    print("\nDone. Open results/benchmark.png to see the comparison graph.")
