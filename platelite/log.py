# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Logging setup shared by every command. Modules use logging.getLogger(__name__)."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Pass as extra=CONSOLE_ONLY for lines with real plate numbers (personal data).
CONSOLE_ONLY = {"console_only": True}
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


def setup_logging(command: str) -> None:
    """Log to the console and to logs/<command>.log."""
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    LOG_DIR.mkdir(exist_ok=True)
    file = RotatingFileHandler(LOG_DIR / f"{command}.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    file.addFilter(lambda record: not getattr(record, "console_only", False))
    handlers = [logging.StreamHandler(), file]
    for h in handlers:
        h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
