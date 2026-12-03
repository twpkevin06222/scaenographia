"""Keep at most one heavy model in VRAM, log peak VRAM per stage, and put the local vLLM server
to sleep while heavy GPU stages run (it holds ~35% of VRAM otherwise)."""

import gc
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx2

log = logging.getLogger(__name__)


def _cuda():
    """torch.cuda if a GPU is usable, else None (CPU-only envs, tests)."""
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda if torch.cuda.is_available() else None


def _free_vram_mb() -> float | None:
    """Free VRAM on the device as the driver sees it, i.e. including other processes like vLLM."""
    cuda = _cuda()
    return cuda.mem_get_info()[0] / 2**20 if cuda else None


def _llm_post(path: str) -> bool:
    """POST to the vLLM dev endpoints; False (quietly) when no server is running."""
    root = (
        os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
        .rstrip("/")
        .removesuffix("/v1")
    )
    try:
        httpx2.post(
            f"{root}{path}", timeout=300
        ).raise_for_status()  # sleep offloads weights: slow-ish
    except httpx2.TransportError:
        return False  # not running: nothing to free
    except httpx2.HTTPStatusError as e:
        log.warning("vLLM %s failed: %s", path, e)
        return False
    return True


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
    def stage(self, stage: str, heavy: bool = False) -> Iterator[None]:
        """Run a stage, then free its model and record its peak VRAM. Heavy stages first put the
        vLLM server to sleep (level 1: weights to CPU RAM) and always wake it afterwards."""
        slept = False
        if heavy:
            log.info(
                "stage %s: free VRAM before LLM sleep %s MB",
                stage,
                _fmt(_free_vram_mb()),
            )
            slept = _llm_post("/sleep?level=1")
            if slept:
                log.info(
                    "stage %s: free VRAM with LLM asleep %s MB",
                    stage,
                    _fmt(_free_vram_mb()),
                )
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
            if slept:
                _llm_post("/wake_up")
                log.info(
                    "stage %s: free VRAM after LLM wake-up %s MB",
                    stage,
                    _fmt(_free_vram_mb()),
                )


def _fmt(mb: float | None) -> str:
    return "n/a" if mb is None else f"{mb:.0f}"


models = ModelManager()
