import logging
from pathlib import Path

def setup_logging(log_dir: Path):
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format=('[%(asctime)s|%(name)s]- %(message)s'),
        datefmt='%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_dir / "output.log"),
            logging.StreamHandler()
        ]
    )