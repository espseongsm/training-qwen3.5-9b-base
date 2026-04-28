from __future__ import annotations

from typing import Any

import torch
from transformers import EvalPrediction, Trainer


def _token_accuracy_counts(logits: torch.Tensor, labels: torch.Tensor) -> tuple[int, int]:
    shifted_logits = logits[..., :-1, :]
    shifted_labels = labels[..., 1:]
    mask = shifted_labels != -100
    total = int(mask.sum().detach().item())
    if total == 0:
        return 0, 0

    predictions = shifted_logits.argmax(dim=-1)
    correct = int((predictions[mask] == shifted_labels[mask]).sum().detach().item())
    return correct, total


def preprocess_logits_for_token_accuracy(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def compute_token_accuracy(eval_pred: EvalPrediction) -> dict[str, float]:
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    shifted_predictions = predictions[..., :-1]
    shifted_labels = labels[..., 1:]
    mask = shifted_labels != -100
    total = int(mask.sum())
    if total == 0:
        return {"token_accuracy": 0.0}

    correct = int((shifted_predictions[mask] == shifted_labels[mask]).sum())
    return {"token_accuracy": correct / total}


class AccuracyTrainer(Trainer):
    def __init__(self, *args: Any, track_token_accuracy: bool = True, **kwargs: Any) -> None:
        self.track_token_accuracy = track_token_accuracy
        self._train_accuracy_correct = 0
        self._train_accuracy_total = 0
        super().__init__(*args, **kwargs)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.get("labels")
        loss, outputs = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )

        logits = getattr(outputs, "logits", None)
        if self.track_token_accuracy and model.training and labels is not None and logits is not None:
            correct, total = _token_accuracy_counts(logits, labels)
            self._train_accuracy_correct += correct
            self._train_accuracy_total += total

        if return_outputs:
            return loss, outputs
        return loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if self.track_token_accuracy and "loss" in logs and self._train_accuracy_total > 0:
            logs = dict(logs)
            logs["train_token_accuracy"] = (
                self._train_accuracy_correct / self._train_accuracy_total
            )
            self._train_accuracy_correct = 0
            self._train_accuracy_total = 0
        super().log(logs, start_time=start_time)
