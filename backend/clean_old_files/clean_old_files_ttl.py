from pathlib import Path
import shutil
import time

def cleanup_old_workspaces(base_dir: str = "generated", max_age_seconds: int = 3600) -> int:
    """Delete session folders inside `base_dir` older than `max_age_seconds`.

    Returns:
        Number of deleted session directories.
    """
    base_path = Path(base_dir).resolve()
    if not base_path.exists():
        return 0

    now = time.time()
    deleted = 0

    for entry in base_path.iterdir():
        if entry.is_dir() and entry.is_relative_to(base_path):
            age = now - entry.stat().st_mtime
            if age > max_age_seconds:
                try:
                    shutil.rmtree(entry)
                    deleted += 1
                except OSError:
                    pass

    return deleted
