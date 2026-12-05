"""Use the native Dense source recovery loop with the DSRL episode client.

Transient source gaps/deadlines censor only the interrupted noise window, wait
for a fresh source, and prepare a new prefix0 segment in the same recording.
"""
import dataclasses
import time
from core.registry import STRATEGY_REGISTRY
from strategy.dense_h8 import DenseH8InferStrategy


@STRATEGY_REGISTRY.register('DSRLRTCStrategy')
@dataclasses.dataclass
class DSRLRTCStrategy(DenseH8InferStrategy):
    def bind_source_rtc(self, client):
        self.client = client

    def start_loop(self, prompt, fetch_chunk, get_observation):
        super().start_loop(prompt, fetch_chunk, get_observation)
        now = time.monotonic()
        self._source_wait = dict(started_at=now, last_capture_time=None,
                                fresh_after=None, last_log_at=now, prepared_capture_time=None)
