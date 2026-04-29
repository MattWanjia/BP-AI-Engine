"""
Logging configuration.

Named log_config.py (not logging.py) to avoid shadowing the stdlib logging
module, which would make `import logging` fail inside this package.
"""

import logging
import sys

from .config import settings


def setup_logging() -> None:
    """Configure root logger.  Call once at application startup."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers if called more than once (e.g. during testing)
    if not root.handlers:
        root.addHandler(handler)

    # Suppress high-frequency noise from third-party libraries
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
