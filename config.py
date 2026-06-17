import torch

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DRAFT_MODEL_NAME = "gpt2"           # ~500MB, fast on CPU
VERIFIER_MODEL_NAME = "gpt2-medium" # ~1.5GB, the "target" model

GAMMA = 4                 # tokens the draft model speculates ahead
BUFFER_SIZE = 128          # how many traces to keep in replay buffer
BATCH_SIZE = 8            # RL update batch size
UPDATE_INTERVAL_SEC = 5   # how often async trainer updates draft weights
LEARNING_RATE = 1e-5
MAX_NEW_TOKENS = 20        # max tokens per full generation
TEMPERATURE = 1.0

DOMAIN_SHIFT_EVERY = 3000  # simulate domain shift every N requests
LOG_EVERY = 100            # log acceptance rate every N requests
RESULTS_DIR = "results"
