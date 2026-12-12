"""Structured logging configuration for the Multi-Agent Platform."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

import backend.config as config


def setup_logging(level_name: str = "INFO") -> logging.Logger:
    """Configure console and rotating file logging once."""
    config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("multi_agent_platform")
    if logger.handlers:
        return logger

    level = getattr(logging, level_name.upper(), logging.INFO)
    logger.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    file_handler = RotatingFileHandler(
        config.LOG_PATH,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger
