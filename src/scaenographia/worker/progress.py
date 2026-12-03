from rq import get_current_job


def report(progress: float, message: str | None = None) -> None:
    """Publish stage progress (0..1) on the running RQ job; no-op outside a worker."""
    job = get_current_job()
    if job is not None:
        job.meta.update(progress=round(progress, 3), message=message)
        job.save_meta()
