"""Cooperative pause checkpoints shared by the CLI and local dashboard."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable


def wait_if_paused(
    pause_file: Path | None,
    stage: str,
    on_state: Callable[[str, str], None] | None = None,
) -> None:
    """Wait at a safe stage boundary while the job's pause marker exists."""
    if pause_file is None or not pause_file.exists():
        return

    message = f"Paused at {stage}; waiting for you to resume."
    logging.getLogger("shorts").info(message)
    if on_state:
        on_state("paused", message)
    while pause_file.exists():
        time.sleep(0.25)

    message = f"Resuming at {stage}."
    logging.getLogger("shorts").info(message)
    if on_state:
        on_state("running", message)

