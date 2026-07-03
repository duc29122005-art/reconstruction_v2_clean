"""
Centralized logging configuration for Face3D pipeline.

All modules obtain their logger via get_logger(__name__) so that
log levels and handlers can be configured once from main.py.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_FMT = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Create or retrieve a named logger with console (and optional file) output.

    Args:
        name: Logger name — use ``__name__`` from the calling module.
        level: Logging level string: DEBUG, INFO, WARNING, ERROR, CRITICAL.
        log_file: Optional path to a log file.  Parent directories are created
                  automatically if they do not exist.

    Returns:
        Configured :class:`logging.Logger` instance.

    Example::

        log = get_logger(__name__)
        log.info("Loading video...")
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers when the logger is requested multiple times.
    if logger.handlers:
        return logger

    logger.setLevel(_resolve_level(level))
    formatter = logging.Formatter(fmt=_FMT, datefmt=_DATE_FMT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        _add_file_handler(logger, log_file, formatter)

    # Prevent propagation to root logger to avoid duplicate output.
    logger.propagate = False
    return logger


def setup_root_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    console: bool = True,
) -> None:
    """
    Configure the root logger for the entire application.

    Should be called once from ``main.py`` before any module-level loggers
    are created so that level and handlers propagate correctly.

    Args:
        level: Logging level string.
        log_file: Optional path to a log file.
        console: Whether to attach a console (stdout) handler.
    """
    root = logging.getLogger()

    # Remove existing handlers to start clean.
    for handler in root.handlers[:]:
        root.removeHandler(handler)

    root.setLevel(_resolve_level(level))
    formatter = logging.Formatter(fmt=_FMT, datefmt=_DATE_FMT)

    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        root.addHandler(ch)

    if log_file:
        _add_file_handler(root, log_file, formatter)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_level(level: str) -> int:
    """Convert a level name string to its integer constant."""
    numeric = getattr(logging, level.upper(), None)
    if not isinstance(numeric, int):
        raise ValueError(
            f"Invalid logging level: '{level}'. "
            f"Valid values: DEBUG, INFO, WARNING, ERROR, CRITICAL."
        )
    return numeric


def _add_file_handler(
    logger: logging.Logger,
    log_file: str,
    formatter: logging.Formatter,
) -> None:
    """Attach a rotating-friendly file handler to *logger*."""
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(path, encoding="utf-8", mode="a")
    fh.setFormatter(formatter)
    logger.addHandler(fh)
