import torch
from dataclasses import dataclass
from models.draft_model import DraftModel
from models.verifier_model import VerifierModel
from config import GAMMA


@dataclass
class DecodeTrace:
    """
    Full record of one speculative decode step.
    Stored in the data buffer and used by the RL trainer.
    """
    prompt_ids: torch.Tensor        # original input token ids
    draft_tokens: torch.Tensor      # what the draft model guessed
    accepted_tokens: torch.Tensor   # subset verifier agreed with
    rejected_tokens: torch.Tensor   # subset verifier rejected
    correction_token: torch.Tensor  # verifier's correction at rejection point
    output_text: str                # final decoded output


def speculative_decode_step(
    prompt: str,
    draft_model: DraftModel,
    verifier_model: VerifierModel,
    gamma: int = GAMMA,
) -> DecodeTrace:
    """
    One full speculative decode cycle:
      1. Draft model generates `gamma` tokens speculatively
      2. Verifier checks all in a single parallel forward pass
      3. Returns a DecodeTrace with accept/reject breakdown for RL training
    """
    input_ids = draft_model.encode(prompt)

    # Step 1: Draft model speculates gamma tokens
    draft_tokens = draft_model.generate(input_ids, gamma)

    # Step 2: Verifier checks all gamma tokens in one shot
    accepted, rejected, correction = verifier_model.verify(input_ids, draft_tokens)

    # Step 3: Build final output = input + accepted + correction
    final_ids = input_ids[0].tolist() + accepted.tolist() + correction.tolist()
    output_text = verifier_model.decode(torch.tensor(final_ids))

    return DecodeTrace(
        prompt_ids=input_ids,
        draft_tokens=draft_tokens,
        accepted_tokens=accepted,
        rejected_tokens=rejected,
        correction_token=correction,
        output_text=output_text,
    )


def acceptance_rate(trace: DecodeTrace) -> float:
    """Fraction of draft tokens the verifier accepted. Range [0, 1]."""
    total = len(trace.accepted_tokens) + len(trace.rejected_tokens)
    if total == 0:
        return 0.0
    return len(trace.accepted_tokens) / total


def speedup_factor(trace: DecodeTrace, gamma: int = GAMMA) -> float:
    """
    Theoretical speedup vs naive autoregressive decoding.
    If all gamma tokens are accepted, we do 1 verifier pass instead of gamma.
    """
    n_accepted = len(trace.accepted_tokens)
    return (n_accepted + 1) / 1  # +1 for the correction token verifier always adds
