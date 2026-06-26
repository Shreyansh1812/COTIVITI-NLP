import logging
import sys
from pathlib import Path

def get_logger(name: str = "cotiviti", level: int = logging.INFO) -> logging.Logger:
    """Create a structured logger.

    The logger writes to both stdout and a rotating file under the
    project ``logs`` directory.  Log format includes timestamp, log level,
    module name and the message.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler – ensure logs directory exists
    logs_dir = Path(__file__).resolve().parents[2] / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(logs_dir / "cotiviti.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
