import torch
from dataclasses import dataclass
from core.speculative_decode import DecodeTrace


@dataclass
class RewardedTrace:
    """DecodeTrace annotated with per-token RL rewards."""
    trace: DecodeTrace
    token_ids: torch.Tensor   # all draft tokens in order
    rewards: torch.Tensor     # +1 for accepted, -1 for rejected


def compute_rewards(trace: DecodeTrace) -> RewardedTrace:
    """
    Map a DecodeTrace to per-token rewards for REINFORCE update.

    Reward scheme (mirrors Aurora paper):
      +1  — draft token accepted by verifier (imitation learning signal)
      -1  — draft token rejected by verifier (negative feedback)

    The asymmetry is intentional: the draft model learns exactly which
    token patterns the verifier agrees with, not just a scalar score.
    """
    accepted = trace.accepted_tokens.tolist()
    rejected = trace.rejected_tokens.tolist()

    token_ids = accepted + rejected
    rewards = [1.0] * len(accepted) + [-1.0] * len(rejected)

    return RewardedTrace(
        trace=trace,
        token_ids=torch.tensor(token_ids, dtype=torch.long),
        rewards=torch.tensor(rewards, dtype=torch.float),
    )


def batch_rewards(traces: list[DecodeTrace]) -> list[RewardedTrace]:
    return [compute_rewards(t) for t in traces]
