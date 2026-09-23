"""Central logging configuration shared by the API and the CLI entry points."""
import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger (stdlib logging only — no extra dependencies).

    `basicConfig` is a no-op when the root logger already has handlers
    (e.g. when running under pytest), so calling this repeatedly is safe.
    """
    logging.basicConfig(
        level=str(level).upper(),
        format=LOG_FORMAT,
        stream=sys.stdout,
    )
    # httpx logs every request at INFO, which is noisy next to our own output
    logging.getLogger("httpx").setLevel(logging.WARNING)