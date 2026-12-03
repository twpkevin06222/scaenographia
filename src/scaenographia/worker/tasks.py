"""The function RQ runs for every job on the "gpu" queue."""

from typing import Any

from rq import get_current_job

from scaenographia.worker.models import models
from scaenographia.worker.progress import report
from scaenographia.worker.stages import HEAVY_STAGES, STAGES


def run_stage(stage: str, project_id: str, params: dict[str, Any]) -> Any:
    with models.stage(stage, heavy=stage in HEAVY_STAGES):
        result = STAGES[stage](project_id, params)
    if (job := get_current_job()) is not None and stage in models.peak_vram_mb:
        job.meta["peak_vram_mb"] = round(models.peak_vram_mb[stage], 1)
    report(1.0, "done")
    return result
