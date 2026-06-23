# Aurora-Lite: Adaptive Speculative Decoding via Online RL


What This Project Solves

LLM inference is slow. Speculative decoding fixes this by using a small fast draft model to guess 5 tokens ahead, and a large verifier model to check all 5 in one parallel pass — giving a significant speedup without changing outputs.
The problem no one talks about: draft models go stale. In production, traffic shifts constantly (finance → coding → science → history). A static draft model trained once sees its acceptance rate collapse from 80% → 35% after a domain shift — and never recovers.


The Solution: A Self-Adapting Draft Model
Aurora-Lite treats the draft model as an RL policy and uses every single inference request as a training signal:
[I
nference]  ──(accept/reject traces)──►  [Rolling Buffer]
     ▲                                           │
     │                                           ▼
[Hot-Swapped Weights] ◄──(REINFORCE update)── [Background Trainer]

**accepted token** → `+ reward` draft was right, reinforce it
**rejected token** → `- reward` draft was wrong, penalize it
**background thread** runs REINFORCE every 5 seconds — inference never pauses
weights are **hot-swapped atomically** under a threading lock — no mid-update reads

**Result:** After a domain shift, Aurora-Lite recovers to ~75% acceptance rate within ~500 requests. A static model stays degraded forever.

---

## Live Demo

![Aurora-Lite Dashboard](assets/dashboard_preview.png)

Run the Gradio dashboard and watch the acceptance rate graph respond to domain shifts in real time:

`
sh
python dashboard/app.py
# Open http://localhost:7860 → click Start Simulation
`
--

## Benchmark Results

| Model | Pre-shift Acceptance | Post-shift Acceptance | Recovery |
|---|---|---|---|
| Static draft (baseline) | ~80% | ~35% | Never |
| **Aurora-Lite (this project)** | **~80%** | **~35% → 75%** | **~500 requests** |

**~25% higher throughput** than a static draft under realistic shifting traffic.

`
sh
python benchmarks/run_benchmark.py
# Generates results/benchmark.png
`
--

## Architecture

`
rora-lite/
├── config.py                    # All hyperparameters
├── models/
│   ├── draft_model.py           # GPT-2 small — speculates γ tokens, supports hot-swap
│   └── verifier_model.py        # GPT-2 medium — single-pass verification
├── core/
│   ├── speculative_decode.py    # Accept/reject loop + DecodeTrace dataclass
│   ├── reward_signal.py         # accept → +1, reject → -1 reward mapping
│   └── data_buffer.py           # Rolling ring buffer (auto-evicts stale traces)
├── training/
│   ├── rl_trainer.py            # REINFORCE: loss = -mean(log_prob × reward)
│   └── async_updater.py         # Daemon thread: sample → train → hot-swap
├── simulation/
│   └── domain_shift.py          # Simulates finance/coding/science/history shifts
├── dashboard/
│   └── app.py                   # Live Gradio UI with real-time acceptance rate graph
└── benchmarks/
    └── run_benchmark.py         # Static vs Aurora-Lite comparison + chart
`
--

## Key Engineering Decisions

**Why REINFORCE and not PPO?**
The reward signal is binary (+1/-1) and episodes are short (γ=4 tokens). PPO's clipped objective and value network add complexity that isn't justified here — REINFORCE converges cleanly and is easier to reason about.

**Why a rolling buffer instead of full experience replay?**
Full replay re-trains on traffic from hours ago, causing the model to drift back to stale patterns. The rolling `dque(maxlen=128)` nsures only recent requests influence gradient updates — critical for domain adaptation.

**Why hot-swap instead of in-place weight update?**
In-place updates during an active forward pass produce garbage outputs. Hot-swapping copies the new `sate_dict` tomically under a `treading.Lock`  inference threads either read the old weights fully or the new weights fully, never a mix.

**Why float16 for the verifier?**
The verifier is never trained — it only runs `trch.no_grad()` orward passes. float16 halves its memory footprint (~1.5GB → ~750MB) with no accuracy cost for argmax verification.

---

## Quick Start

### Prerequisites
- thon 3.11
- cOS (Apple Silicon MPS supported), Linux, or Windows
- GB disk space for model cache (downloaded once, auto-cached)

### Install

`
sh
git clone https://github.com/YOUR_USERNAME/aurora-lite.git
cd aurora-lite
python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
`
## Run the live dashboard

`
sh
python dashboard/app.py
`
pen `htp://localhost:7860`  click **Start Simulation**

Watch the acceptance rate graph live. Domain shifts happen every 3000 requests — you'll see the rate drop, then recover as RL training kicks in.

### Run the benchmark

`
sh
python benchmarks/run_benchmark.py
`
enerates `rsults/benchmark.png`  the comparison chart showing static vs adaptive behavior across domain shifts.

### Configuration

All tunable parameters in `cnfig.py`:

`
thon
DRAFT_MODEL_NAME    = "gpt2"         # swap to "TinyLlama/TinyLlama-1.1B" for stronger draft
VERIFIER_MODEL_NAME = "gpt2-medium"  # swap to "gpt2-large" for stronger verifier
GAMMA               = 4              # tokens speculated per step
BUFFER_SIZE         = 128            # rolling buffer capacity
BATCH_SIZE          = 8              # RL update batch size
UPDATE_INTERVAL_SEC = 5              # how often background trainer fires
DOMAIN_SHIFT_EVERY  = 3000           # simulate shift every N requests
`
--

## Models Used

No manual downloads needed. Models auto-download via HuggingFace on first run and cache to `~.cache/huggingface/`:

| Model | Role | Size | Download |
|---|---|---|---|
| `gt2`  Draft model (trained via RL) | ~500MB | Automatic |
| `gt2-medium`  Verifier model (frozen) | ~1.5GB | Automatic |

---

## Tech Stack

`PTorch`  `HggingFace Transformers`  `TL`  `Gadio`  `Mtplotlib`  `Pthon 3.11`
---

## Concepts Covered

This project touches: speculative decoding, online reinforcement learning, REINFORCE policy gradient, reward shaping, rolling experience replay, atomic weight hot-swapping, async multithreaded ML, domain shift simulation, and Apple Silicon (MPS) optimization.

Full theory walkthrough in [`CNCEPTS.md`]CONCEPTS.md) — every file, every concept, explained from scratch.

---

## Inspired By
> Aurora: Adaptive Speculative Decoding      via Online Reinforcement Learning*
>Te core insight: treating the draft model as an RL policy and using live accept/reject signals as rewards creates a self-improving flywheel that keeps speculative decoding fast under real-world production drift.
