"""Structured logging with loguru – console + rotating file."""

import sys

from loguru import logger as _logger

from app.config import LOG_FILE, LOG_DIR, LOG_LEVEL

LOG_DIR.mkdir(parents=True, exist_ok=True)

_logger.remove()  # remove default handler

_logger.add(
    sys.stdout,
    level=LOG_LEVEL,
    format=(
        "<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | "
        "<cyan>{name}</cyan> - <level>{message}</level>"
    ),
)

_logger.add(
    str(LOG_FILE),
    level="DEBUG",
    rotation="50 MB",
    retention=5,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} - {message}",
)

logger = _logger
