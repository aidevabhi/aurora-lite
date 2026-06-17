import threading
import time
import logging
from core.data_buffer import DataBuffer
from training.rl_trainer import RLTrainer
from config import BATCH_SIZE, UPDATE_INTERVAL_SEC

logger = logging.getLogger(__name__)


class AsyncUpdater:
    """
    Runs RL training in a background thread so inference is never blocked.

    Flow:
      1. Inference thread pushes DecodeTraces into DataBuffer
      2. This background thread samples from the buffer every UPDATE_INTERVAL_SEC
      3. RLTrainer computes gradient update on the sample
      4. New weights are hot-swapped into draft_model atomically
      5. Inference continues with improved draft weights

    This is the core of the Aurora flywheel: serve → collect → train → swap → repeat.
    """

    def __init__(self, draft_model, buffer: DataBuffer, trainer: RLTrainer):
        self.draft_model = draft_model
        self.buffer = buffer
        self.trainer = trainer
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._train_loop, daemon=True)
        self.update_count = 0
        self.last_loss_info = "no updates yet"

    def start(self):
        self._thread.start()
        logger.info("AsyncUpdater started — training in background")

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=5)
        logger.info("AsyncUpdater stopped")

    def _train_loop(self):
        while not self._stop_event.is_set():
            time.sleep(UPDATE_INTERVAL_SEC)

            if not self.buffer.is_ready(BATCH_SIZE):
                logger.debug(
                    f"Buffer has {len(self.buffer)}/{BATCH_SIZE} traces — waiting"
                )
                continue

            try:
                batch = self.buffer.sample(BATCH_SIZE)
                new_weights = self.trainer.update(batch)
                self.draft_model.hot_swap_weights(new_weights)
                self.update_count += 1
                self.last_loss_info = f"update #{self.update_count} done"
                logger.info(f"Hot-swapped weights — {self.last_loss_info}")
            except Exception as e:
                logger.warning(f"RL update failed: {e}")

    @property
    def is_running(self) -> bool:
        return self._thread.is_alive()
