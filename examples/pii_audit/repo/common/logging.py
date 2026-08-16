"""Thin wrapper over the stdlib logger, so sinks can be swapped centrally."""

import logging

log = logging.getLogger("app")


def configure(level="INFO"):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")
    return log
