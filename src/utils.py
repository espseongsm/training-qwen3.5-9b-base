from __future__ import annotations

import json
import logging
from pathlib import Path

from transformers import set_seed

from src.config import TrainConfig
from src.tui import should_use_tui


def prepare_run_dir(config: TrainConfig) -> Path:
    run_dir = Path(config.output_dir) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    (run_dir / "samples").mkdir(exist_ok=True)
    return run_dir


def setup_logging(run_dir: Path, console: bool = True) -> logging.Logger:
    logger = logging.getLogger("training-qwen3.5")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(run_dir / "logs" / "train.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def save_config(config: TrainConfig, run_dir: Path) -> None:
    config_path = run_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2, ensure_ascii=False)


def save_metrics(metrics: dict, run_dir: Path) -> None:
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)


def initialize_run(config: TrainConfig) -> tuple[Path, logging.Logger]:
    run_dir = prepare_run_dir(config)
    logger = setup_logging(run_dir, console=not should_use_tui(config.tui))
    set_seed(config.seed)
    save_config(config, run_dir)
    return run_dir, logger
