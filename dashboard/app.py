import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threading
import time
import logging
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from models import DraftModel, VerifierModel
from core import speculative_decode_step, acceptance_rate, DataBuffer
from training import RLTrainer, AsyncUpdater
from simulation import DomainShiftSchedule
from config import GAMMA, LOG_EVERY, DOMAIN_SHIFT_EVERY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Global state shared between inference thread and Gradio UI ──────────────
_state = {
    "running": False,
    "request_idx": 0,
    "acceptance_log": [],   # list of (request_idx, acceptance_rate, domain)
    "current_domain": "—",
    "current_output": "",
    "updater_count": 0,
    "draft_model": None,
    "verifier_model": None,
    "buffer": None,
    "updater": None,
}
_lock = threading.Lock()


def _load_models():
    logger.info("Loading models (this may take a minute on first run)...")
    draft = DraftModel()
    verifier = VerifierModel()
    buffer = DataBuffer()
    trainer = RLTrainer(draft)
    updater = AsyncUpdater(draft, buffer, trainer)
    logger.info("Models loaded.")
    return draft, verifier, buffer, updater


def _inference_loop():
    schedule = DomainShiftSchedule(shift_every=DOMAIN_SHIFT_EVERY)
    window = []  # rolling window for smoothed acceptance rate

    while _state["running"]:
        idx = _state["request_idx"]
        prompt, domain = schedule.get_prompt(idx)

        try:
            trace = speculative_decode_step(
                prompt,
                _state["draft_model"],
                _state["verifier_model"],
                gamma=GAMMA,
            )
            rate = acceptance_rate(trace)
            _state["buffer"].push(trace)

            window.append(rate)
            if len(window) > LOG_EVERY:
                window.pop(0)

            with _lock:
                _state["request_idx"] += 1
                _state["current_domain"] = domain
                _state["current_output"] = trace.output_text[:200]
                _state["updater_count"] = _state["updater"].update_count

                if idx % LOG_EVERY == 0:
                    smoothed = sum(window) / len(window)
                    _state["acceptance_log"].append(
                        (idx, round(smoothed * 100, 2), domain)
                    )

        except Exception as e:
            logger.warning(f"Inference error at step {idx}: {e}")
            time.sleep(0.5)


def start_simulation():
    if _state["running"]:
        return "Already running."

    if _state["draft_model"] is None:
        draft, verifier, buffer, updater = _load_models()
        _state["draft_model"] = draft
        _state["verifier_model"] = verifier
        _state["buffer"] = buffer
        _state["updater"] = updater

    _state["running"] = True
    _state["request_idx"] = 0
    _state["acceptance_log"] = []

    _state["updater"].start()
    thread = threading.Thread(target=_inference_loop, daemon=True)
    thread.start()
    return "Simulation started."


def stop_simulation():
    _state["running"] = False
    if _state["updater"]:
        _state["updater"].stop()
    return "Simulation stopped."


def get_plot():
    with _lock:
        log = list(_state["acceptance_log"])

    if len(log) < 2:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.set_title("Acceptance Rate — waiting for data...")
        ax.set_xlabel("Requests")
        ax.set_ylabel("Acceptance Rate (%)")
        ax.set_ylim(0, 100)
        return fig

    df = pd.DataFrame(log, columns=["request", "acceptance_rate", "domain"])

    fig, ax = plt.subplots(figsize=(10, 4))
    domains = df["domain"].unique()
    colors = {"finance": "#2196F3", "coding": "#4CAF50", "science": "#FF9800", "history": "#9C27B0"}

    for domain in domains:
        mask = df["domain"] == domain
        ax.plot(
            df.loc[mask, "request"],
            df.loc[mask, "acceptance_rate"],
            label=domain,
            color=colors.get(domain, "gray"),
            linewidth=2,
        )

    # Draw vertical lines at domain shifts
    for shift_point in range(DOMAIN_SHIFT_EVERY, df["request"].max(), DOMAIN_SHIFT_EVERY):
        ax.axvline(x=shift_point, color="red", linestyle="--", alpha=0.5, linewidth=1)

    ax.set_title("Aurora-Lite: Draft Model Acceptance Rate Over Time\n(red dashes = domain shift events)", fontsize=12)
    ax.set_xlabel("Number of Requests")
    ax.set_ylabel("Acceptance Rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def get_stats():
    with _lock:
        idx = _state["request_idx"]
        domain = _state["current_domain"]
        output = _state["current_output"]
        updates = _state["updater_count"]
        buf_size = len(_state["buffer"]) if _state["buffer"] else 0

    return (
        f"**Requests processed:** {idx}\n\n"
        f"**Current domain:** {domain}\n\n"
        f"**Buffer size:** {buf_size}\n\n"
        f"**RL weight updates:** {updates}\n\n"
        f"**Latest output:**\n> {output}"
    )


# ── Gradio UI ────────────────────────────────────────────────────────────────
with gr.Blocks(title="Aurora-Lite") as demo:
    gr.Markdown("""
    # Aurora-Lite: Adaptive Speculative Decoding
    **Online RL-based draft model that adapts to live traffic in real time.**

    - A small draft model (GPT-2) speculates tokens ahead
    - A larger verifier (GPT-2-medium) checks them in one pass
    - Accepted/rejected tokens feed a REINFORCE training loop running in the background
    - Watch the acceptance rate *drop on domain shift* then *recover* as Aurora adapts
    """)

    with gr.Row():
        start_btn = gr.Button("▶ Start Simulation", variant="primary")
        stop_btn = gr.Button("⏹ Stop Simulation", variant="secondary")
        status_box = gr.Textbox(label="Status", interactive=False, scale=2)

    plot_output = gr.Plot(label="Acceptance Rate Over Time")
    stats_output = gr.Markdown()

    start_btn.click(fn=start_simulation, outputs=status_box)
    stop_btn.click(fn=stop_simulation, outputs=status_box)

    # Initial load when page opens
    demo.load(fn=get_plot, outputs=plot_output)
    demo.load(fn=get_stats, outputs=stats_output)

    # Auto-refresh every 3 seconds
    timer = gr.Timer(3)
    timer.tick(fn=get_plot, outputs=plot_output)
    timer.tick(fn=get_stats, outputs=stats_output)

    gr.Markdown("""
    ---
    **How to read the graph:**
    - Each colored segment = one domain (finance / coding / science / history)
    - Red dashed lines = domain shift events
    - The acceptance rate drops at each shift (draft model guesses poorly for the new domain)
    - Aurora's RL loop recovers the rate within ~500 requests
    """)


if __name__ == "__main__":
    demo.launch(share=False, server_port=7860, theme=gr.themes.Soft())
