"""Keep at most one heavy model in VRAM and log peak VRAM per stage."""

import gc
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)


def _cuda():
    """torch.cuda if a GPU is usable, else None (CPU-only envs, tests)."""
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda if torch.cuda.is_available() else None


class ModelManager:
    def __init__(self) -> None:
        self.name: str | None = None
        self.model: Any = None
        self.peak_vram_mb: dict[str, float] = {}

    def get(self, name: str, loader: Callable[[], Any]) -> Any:
        """Return model `name`, unloading whatever other model is resident first."""
        if self.name != name:
            self.unload()
            log.info("loading model %s", name)
            self.model, self.name = loader(), name
        return self.model

    def unload(self) -> None:
        if self.name is not None:
            log.info("unloading model %s", self.name)
        self.model = self.name = None
        gc.collect()
        if cuda := _cuda():
            cuda.empty_cache()

    @contextmanager
    def stage(self, stage: str) -> Iterator[None]:
        """Run a stage, then free its model and record its peak VRAM."""
        cuda = _cuda()
        if cuda:
            cuda.reset_peak_memory_stats()
        try:
            yield
        finally:
            if cuda:
                self.peak_vram_mb[stage] = cuda.max_memory_allocated() / 2**20
                log.info("stage %s peak VRAM %.0f MB", stage, self.peak_vram_mb[stage])
            self.unload()


models = ModelManager()
