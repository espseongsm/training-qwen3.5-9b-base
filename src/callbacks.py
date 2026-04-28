from __future__ import annotations

import logging
import math
import time

from transformers import TrainerCallback

from src.tui import TrainingDashboard


def _format_seconds(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ProgressCallback(TrainerCallback):
    def __init__(self, logger: logging.Logger, dashboard: TrainingDashboard | None = None) -> None:
        self.logger = logger
        self.dashboard = dashboard
        self.start_time: float | None = None
        self.last_logged_step = -1

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.monotonic()
        self.logger.info("Training started | total_steps=%s | epochs=%s", state.max_steps, args.num_train_epochs)
        if self.dashboard:
            self.dashboard.on_train_begin(state.max_steps, args.num_train_epochs)

    def on_step_end(self, args, state, control, **kwargs):
        if self.start_time is None:
            return
        if state.global_step <= 0 or state.global_step == self.last_logged_step:
            return

        self.last_logged_step = state.global_step
        elapsed = time.monotonic() - self.start_time
        if state.max_steps > 0:
            progress = state.global_step / state.max_steps
            remaining = 0.0 if progress <= 0 else elapsed * (1 - progress) / progress
            percent = progress * 100
        else:
            remaining = math.nan
            percent = 0.0

        epoch = 0.0 if state.epoch is None else state.epoch
        if self.dashboard:
            self.dashboard.update_progress(
                step=state.global_step,
                total_steps=state.max_steps,
                epoch=epoch,
                percent=percent,
                eta_seconds=None if math.isnan(remaining) else remaining,
            )
        self.logger.info(
            "Progress | step=%s/%s (%.1f%%) | epoch=%.2f | elapsed=%s | eta=%s",
            state.global_step,
            state.max_steps,
            percent,
            epoch,
            _format_seconds(elapsed),
            _format_seconds(remaining) if not math.isnan(remaining) else "unknown",
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return

        if self.dashboard:
            self.dashboard.update_metrics(logs)

        interesting_keys = (
            "loss",
            "eval_loss",
            "train_token_accuracy",
            "eval_token_accuracy",
            "learning_rate",
            "grad_norm",
            "epoch",
        )
        summary = []
        for key in interesting_keys:
            if key in logs:
                value = logs[key]
                if isinstance(value, float):
                    summary.append(f"{key}={value:.6f}")
                else:
                    summary.append(f"{key}={value}")

        if summary:
            self.logger.info("Metrics | %s", " | ".join(summary))

    def on_save(self, args, state, control, **kwargs):
        self.logger.info("Checkpoint saved | step=%s", state.global_step)
        if self.dashboard:
            self.dashboard.on_save()

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_loss" in metrics:
            self.logger.info("Evaluation complete | step=%s | eval_loss=%.6f", state.global_step, metrics["eval_loss"])
        else:
            self.logger.info("Evaluation complete | step=%s", state.global_step)
        if self.dashboard:
            self.dashboard.on_evaluate(metrics)

    def on_train_end(self, args, state, control, **kwargs):
        if self.start_time is None:
            return
        elapsed = time.monotonic() - self.start_time
        self.logger.info("Training finished | total_elapsed=%s", _format_seconds(elapsed))
        if self.dashboard:
            self.dashboard.finish()
