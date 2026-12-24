"""Flags for scripts/status_phase2.sh. No torch, no nuScenes.

The status script has to run on the login node, so this module stays
stdlib-only and reads the JSON files a training chunk already wrote.
"""

from __future__ import annotations

import math


def run_flags(progress: dict | None, chunk: dict | None, job_running: bool, done: bool) -> list[str]:
    """Return human-readable problems for one checkpoint directory.

    A NaN loss is always flagged. A step that is still the chunk's starting
    step is flagged only after that chunk has left the queue and the run is
    not finished. A job that is still pending or running is left alone.

    Args:
        progress (dict | None): Parsed ``progress.json``, or None if missing.
        chunk (dict | None): Parsed ``chunk.json`` for the last job, or None.
        job_running (bool): True while the SLURM job is pending or running.
        done (bool): True when ``DONE`` exists for this run.

    Returns:
        list[str]: Zero or more flag strings. Empty means no problem found.
    """
    flags: list[str] = []
    if not progress:
        return flags
    loss = progress.get("loss")
    if isinstance(loss, (int, float)) and not math.isfinite(float(loss)):
        flags.append("loss is NaN")
    if done or job_running or not chunk:
        return flags
    if not chunk.get("slurm_job_id"):
        return flags
    if int(progress.get("step", -1)) == int(chunk.get("step", -2)):
        flags.append("step did not advance in the last job")
    return flags
