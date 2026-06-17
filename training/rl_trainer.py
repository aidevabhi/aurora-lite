import torch
import torch.nn.functional as F
from torch.optim import AdamW
from core.reward_signal import RewardedTrace, batch_rewards
from core.speculative_decode import DecodeTrace
from config import LEARNING_RATE, BATCH_SIZE


class RLTrainer:
    """
    REINFORCE-based trainer for the draft model.

    Aurora uses a policy gradient approach:
      loss = -sum(log_prob(token) * reward)

    Accepted tokens get positive reward → their log probs are maximized.
    Rejected tokens get negative reward → their log probs are minimized.
    This is equivalent to online imitation learning from the verifier.
    """

    def __init__(self, draft_model):
        self.draft_model = draft_model
        self.optimizer = AdamW(draft_model.parameters(), lr=LEARNING_RATE)

    def update(self, traces: list[DecodeTrace]) -> dict:
        """
        Run one REINFORCE gradient step on a batch of DecodeTraces.
        Returns new state_dict for hot-swapping into the inference model.
        """
        rewarded = batch_rewards(traces)
        total_loss = torch.tensor(0.0, requires_grad=True)
        valid_count = 0

        self.draft_model.model.train()

        for rt in rewarded:
            if len(rt.token_ids) == 0:
                continue

            prompt_ids = rt.trace.prompt_ids  # (1, seq_len)

            # Build the full sequence: prompt + draft tokens
            draft_tokens = rt.trace.draft_tokens  # (1, gamma)
            full_input = torch.cat([prompt_ids, draft_tokens[:, :-1]], dim=1)
            target_ids = torch.cat([prompt_ids[:, 1:], draft_tokens], dim=1)

            logits = self.draft_model.get_logits(full_input)

            # Only compute loss over the draft token positions
            draft_start = prompt_ids.shape[1] - 1
            draft_logits = logits[0, draft_start: draft_start + len(rt.token_ids), :]
            draft_targets = rt.token_ids

            if draft_logits.shape[0] != len(draft_targets):
                continue

            log_probs = F.log_softmax(draft_logits, dim=-1)
            token_log_probs = log_probs[
                torch.arange(len(draft_targets)), draft_targets
            ]

            # REINFORCE: loss = -mean(log_prob * reward)
            rewards = rt.rewards
            loss_contribution = -(token_log_probs * rewards).mean()
            total_loss = total_loss + loss_contribution
            valid_count += 1

        if valid_count == 0:
            self.draft_model.model.eval()
            return self.draft_model.state_dict()

        avg_loss = total_loss / valid_count
        self.optimizer.zero_grad()
        avg_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.draft_model.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.draft_model.model.eval()
        return self.draft_model.state_dict()
