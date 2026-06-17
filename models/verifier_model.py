import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import VERIFIER_MODEL_NAME, TEMPERATURE, DEVICE


class VerifierModel:
    """
    Large trusted model that verifies draft tokens in a single parallel forward pass.
    Never updated — acts as the ground truth throughout the experiment.
    """

    def __init__(self, model_name: str = VERIFIER_MODEL_NAME):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
        self.device = torch.device(DEVICE)
        self.model = self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def verify(
        self,
        input_ids: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Core speculative decoding verification step.

        Runs ONE forward pass over (input_ids + draft_tokens) and checks
        whether each draft token matches the verifier's argmax prediction.

        Returns:
            accepted_tokens  — tensor of tokens the verifier agrees with
            rejected_tokens  — tensor of tokens the verifier rejects
            correction_token — verifier's own token at the first rejection point
        """
        gamma = draft_tokens.shape[1]
        full_sequence = torch.cat([input_ids, draft_tokens], dim=1).to(self.device)

        with torch.no_grad():
            outputs = self.model(full_sequence)
            logits = outputs.logits.cpu()  # (1, seq_len, vocab_size)

        accepted = []
        rejected = []
        correction_token = None

        for i in range(gamma):
            # Position in full_sequence where verifier predicts token i+1
            verifier_pos = input_ids.shape[1] - 1 + i
            verifier_next = logits[0, verifier_pos, :].argmax(dim=-1).item()
            draft_token = draft_tokens[0, i].item()

            if draft_token == verifier_next:
                accepted.append(draft_token)
            else:
                rejected.append(draft_token)
                correction_token = verifier_next
                break  # stop at first mismatch per speculative decoding spec

        accepted_tensor = torch.tensor(accepted, dtype=torch.long)
        rejected_tensor = torch.tensor(rejected, dtype=torch.long)
        correction_tensor = (
            torch.tensor([correction_token], dtype=torch.long)
            if correction_token is not None
            else torch.tensor([], dtype=torch.long)
        )

        return accepted_tensor, rejected_tensor, correction_tensor

    def encode(self, text: str) -> torch.Tensor:
        return self.tokenizer.encode(text, return_tensors="pt")

    def decode(self, token_ids: torch.Tensor) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)