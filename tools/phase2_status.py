"""Login-node status for the Phase 2 chain. Reads logs and asks SLURM.

Does not train, evaluate, or open nuScenes. progress.json is status only;
resume itself reads last.pt. Flags cover a NaN loss and a chunk whose step
did not advance after the job left the queue.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_flags():
    """Load the flag helper without importing the utils package.

    ``utils/__init__.py`` pulls in the dataset, which needs OpenCV. The
    status command has to run with the login node's python3.

    Returns:
        The ``run_flags`` callable from utils/status.py.
    """
    import importlib.util

    path = ROOT / "utils" / "status.py"
    spec = importlib.util.spec_from_file_location("phase2_run_flags", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.run_flags


run_flags = _run_flags()

JOBS_FILE = ROOT / "outputs" / "slurm" / "phase2-jobs.txt"


def _read_json(path: Path) -> dict | None:
    """Load a JSON object, or None if the file is missing or invalid.

    Args:
        path: File to read.

    Returns:
        Parsed dict, or None when the file is absent or not JSON.
    """
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _jobs() -> dict[str, str]:
    """Parse outputs/slurm/phase2-jobs.txt into KEY=value pairs.

    Comment lines and lines without ``=`` are skipped. Missing file yields
    an empty dict so status can still print squeue.

    Returns:
        Mapping of job-file keys to string values.
    """
    if not JOBS_FILE.is_file():
        return {}
    found = {}
    for line in JOBS_FILE.read_text().splitlines():
        if "=" not in line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        found[key.strip()] = value.strip()
    return found


def _run(command: list[str]) -> str:
    """Run a SLURM CLI and return combined stdout, or empty on failure.

    Args:
        command: Argv list, typically squeue or sacct.

    Returns:
        Captured text. Empty string if the binary is missing or the command
        failed, so a laptop without SLURM still prints the rest of the report.
    """
    try:
        return subprocess.check_output(command, stderr=subprocess.STDOUT, text=True)
    except FileNotFoundError:
        return ""
    except subprocess.CalledProcessError as exc:
        return exc.output or ""


def _age(path: Path) -> str:
    """Human-readable age of last.pt from its mtime.

    Args:
        path: Checkpoint path.

    Returns:
        ``no last.pt``, or an age in seconds, minutes, or hours.
    """
    if not path.is_file():
        return "no last.pt"
    seconds = max(0.0, time.time() - path.stat().st_mtime)
    if seconds < 90:
        return f"{int(seconds)} s old"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min old"
    return f"{seconds / 3600:.1f} h old"


def _tail(path: Path, lines: int = 8) -> str:
    """Last lines of a log, or a placeholder when the log is missing.

    Args:
        path: Log file.
        lines: How many trailing lines to keep.

    Returns:
        Joined tail text, or a short placeholder string.
    """
    if not path.is_file():
        return "(no log yet)"
    text = path.read_text(errors="replace").splitlines()
    if not text:
        return "(empty log)"
    return "\n".join(text[-lines:])


def _newest(pattern: str) -> Path | None:
    """Newest file matching a glob under the repo root, by mtime.

    Args:
        pattern: Glob relative to ROOT, such as outputs/slurm/lss-ipm-*.out.

    Returns:
        The newest match, or None when nothing matches.
    """
    matches = sorted(ROOT.glob(pattern), key=lambda path: path.stat().st_mtime)
    return matches[-1] if matches else None


def _running_ids() -> set[str]:
    """Job ids currently in this user's squeue, including array parents.

    Array tasks appear as ``123_4``. Both the parent id and the full task id
    are kept so a chunk.json slurm_job_id can match either form.

    Returns:
        Set of id strings. Empty when squeue is unavailable.
    """
    text = _run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i"])
    if not text:
        return set()
    found = set()
    for line in text.splitlines():
        job = line.strip()
        if not job:
            continue
        found.add(job.split("_", 1)[0])
        found.add(job)
    return found


def _fmt(value) -> str:
    """Format a status number for printing.

    Args:
        value: None, float, or other printable value.

    Returns:
        ``n/a``, a four-decimal float, or str(value).
    """
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _report_run(name: str, directory: Path, running: set[str]) -> None:
    """Print one run's progress, val IoU, checkpoint age, flags, and log tail.

    Args:
        name: ``ipm`` or ``view``. Selects the SLURM log prefix.
        directory: Checkpoint directory with progress.json, last.pt, DONE, STOP.
        running: Job ids currently in squeue.
    """
    progress = _read_json(directory / "progress.json") or {}
    chunk = _read_json(directory / "chunk.json")
    done = (directory / "DONE").is_file()
    stopped = (directory / "STOP").is_file()
    job_id = str((chunk or {}).get("slurm_job_id") or "")
    job_running = bool(job_id) and job_id in running
    flags = run_flags(progress or None, chunk, job_running, done)
    if stopped:
        flags.append("STOP file is present; the chain will not continue")
    state = "DONE" if done else "STOP" if stopped else "running" if job_running else "idle"
    print(f"## {name}  [{state}]")
    print(f"dir: {directory}")
    print(
        "step {step}  epoch {epoch}  loss {loss}  logged vehicle IoU {iou}  "
        "visible vehicle IoU {visible}  lr {lr}".format(
            step=progress.get("step", "n/a"),
            epoch=progress.get("epoch", "n/a"),
            loss=_fmt(progress.get("loss")),
            iou=_fmt(progress.get("vehicle_iou")),
            visible=_fmt(progress.get("vehicle_iou_visible")),
            lr=_fmt(progress.get("lr")),
        )
    )
    eval_json = _read_json(directory / "eval.json") or {}
    val_iou = ((eval_json.get("iou_0.5") or {}).get("vehicle"))
    if val_iou is None:
        print("val vehicle IoU: not yet (the eval job has not written eval.json)")
    else:
        visible = (eval_json.get("iou_visible_0.5") or {}).get("vehicle")
        print(f"val vehicle IoU: {_fmt(val_iou)}  val visible vehicle IoU: {_fmt(visible)}")
        print(f"commit {_fmt(eval_json.get('commit'))}  seed {_fmt(eval_json.get('seed'))}")
    print(f"checkpoint: {_age(directory / 'last.pt')}")
    if chunk:
        print(f"last chunk job {chunk.get('slurm_job_id')} started at step {chunk.get('step')}")
    if flags:
        print("FLAG: " + "; ".join(flags))
    log_name = "lss-ipm" if name == "ipm" else "lss-view"
    latest = _newest(f"outputs/slurm/{log_name}-*.out")
    print(f"log: {latest if latest else '(none)'}")
    print(_tail(latest) if latest else "(no log yet)")
    print()


def main() -> None:
    """Print queue state, sacct for recorded job ids, and both Phase 2 runs.

    Reads the jobs file written by run_phase2_full.sh. Checkpoint directories
    default to /scratch/$USER/lss-phase2-ipm and ...-view when the file omits
    them. Does not start training or eval.
    """
    jobs = _jobs()
    user = os.environ.get("USER", "")
    print(f"Phase 2 status for {user or 'this user'}")
    if JOBS_FILE.is_file():
        print(f"jobs file: {JOBS_FILE}")
    else:
        print("jobs file: not written yet (run bash scripts/run_phase2_full.sh)")
    print()
    queue = _run(["squeue", "-u", user, "-o", "%.12i %.18j %.10T %.12M %R"])
    if queue:
        print("squeue:")
        print(queue.rstrip())
    else:
        print("squeue is not available on this machine, or this user has no jobs.")
    ids = []
    for key in ("CACHE_JOB", "FINALIZE_JOB", "IPM_JOBS", "VIEW_JOBS", "EVAL_IPM_JOB", "EVAL_VIEW_JOB", "COLLECT_JOB"):
        raw = jobs.get(key) or ""
        ids.extend(part for part in raw.split(",") if part)
    if ids:
        acct = _run(
            ["sacct", "-j", ",".join(ids), "--format=JobID,JobName%18,State,Elapsed,ExitCode", "-n", "-P"]
        )
        if acct.strip():
            print()
            print("sacct:")
            print(acct.rstrip())
    print()
    running = _running_ids()
    user_name = user or "USER"
    ipm = Path(jobs.get("IPM_DIR") or f"/scratch/{user_name}/lss-phase2-ipm")
    view = Path(jobs.get("VIEW_DIR") or f"/scratch/{user_name}/lss-phase2-view")
    _report_run("ipm", ipm, running)
    _report_run("view", view, running)
    cache_log = _newest("outputs/slurm/lss-cache-*.out")
    if cache_log:
        print("## label cache")
        print(f"log: {cache_log}")
        print(_tail(cache_log))


if __name__ == "__main__":
    main()
