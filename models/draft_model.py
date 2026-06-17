import torch
import threading
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import DRAFT_MODEL_NAME, TEMPERATURE, DEVICE


class DraftModel:
    """
    Small fast model that speculatively generates gamma tokens ahead.
    Weights can be hot-swapped by the async RL trainer without stopping inference.
    """

    def __init__(self, model_name: str = DRAFT_MODEL_NAME):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.device = torch.device(DEVICE)
        self.model = self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Lock protects weight swaps from racing with active inference
        self._lock = threading.Lock()

    def generate(self, input_ids: torch.Tensor, gamma: int) -> torch.Tensor:
        """
        Generate gamma speculative tokens given input_ids.
        Returns tensor of shape (1, gamma) containing the draft token ids.
        """
        input_ids = input_ids.to(self.device)
        with self._lock:
            with torch.no_grad():
                output = self.model.generate(
                    input_ids,
                    max_new_tokens=gamma,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        return output[:, input_ids.shape[1]:].cpu()

    def get_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning logits — used by RL trainer to compute log probs.
        """
        input_ids = input_ids.to(self.device)
        with self._lock:
            outputs = self.model(input_ids)
        return outputs.logits.cpu()

    def hot_swap_weights(self, new_state_dict: dict):
        """
        Atomically replace model weights with updated ones from RL trainer.
        Inference continues uninterrupted; the lock ensures no mid-swap reads.
        """
        with self._lock:
            self.model.load_state_dict({k: v.to(self.device) for k, v in new_state_dict.items()})
            self.model.eval()

    def state_dict(self) -> dict:
        with self._lock:
            return {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

    def parameters(self):
        return self.model.parameters()

    def encode(self, text: str) -> torch.Tensor:
        return self.tokenizer.encode(text, return_tensors="pt")

    def decode(self, token_ids: torch.Tensor) -> str:
        return self.tokenizer.decode(token_ids[0], skip_special_tokens=True)