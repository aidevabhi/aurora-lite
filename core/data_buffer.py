import random
from collections import deque
from core.speculative_decode import DecodeTrace
from config import BUFFER_SIZE


class DataBuffer:
    """
    Rolling ring buffer that stores recent DecodeTraces.

    The RL trainer samples batches from here.
    Older traces are evicted automatically as new ones arrive —
    this is what keeps the draft model adapting to current traffic,
    not stale patterns from hours ago.
    """

    def __init__(self, maxlen: int = BUFFER_SIZE):
        self._buffer: deque[DecodeTrace] = deque(maxlen=maxlen)

    def push(self, trace: DecodeTrace):
        self._buffer.append(trace)

    def sample(self, batch_size: int) -> list[DecodeTrace]:
        batch_size = min(batch_size, len(self._buffer))
        return random.sample(list(self._buffer), batch_size)

    def __len__(self) -> int:
        return len(self._buffer)

    def is_ready(self, min_size: int) -> bool:
        return len(self._buffer) >= min_size
