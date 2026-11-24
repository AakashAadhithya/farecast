"""Logging setup shared by all pipeline stages.

Logs go to the console (so DVC and the worker show them) and to ``logs/farecast.log``
(so failures can be audited later).
"""

import logging
import os
from pathlib import Path

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to the console and to logs/farecast.log.

    Calling this twice with the same name returns the same logger without
    adding duplicate handlers.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level = os.environ.get("FARECAST_LOG_LEVEL", "INFO").upper()
    logger.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_dir = Path(os.environ.get("FARECAST_LOG_DIR", "logs"))
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "farecast.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        logger.warning("Cannot write to %s; logging to the console only", log_dir)

    logger.propagate = False
    return logger
