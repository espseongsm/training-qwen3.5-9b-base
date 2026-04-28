from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizerBase

from src.config import TrainConfig


def _has_valid_messages(example: dict[str, Any]) -> bool:
    messages = example.get("messages")
    return isinstance(messages, list) and len(messages) > 0


def _has_instruction_target(example: dict[str, Any]) -> bool:
    instruction = example.get("instruction") or example.get("prompt") or example.get("question")
    output = (
        example.get("output")
        or example.get("response")
        or example.get("answer")
        or example.get("completion")
    )
    return bool(instruction and output)


def _is_supported_example(example: dict[str, Any]) -> bool:
    return _has_valid_messages(example) or _has_instruction_target(example)


def _build_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    if _has_valid_messages(example):
        messages = example["messages"]
        return messages

    instruction = example.get("instruction") or example.get("prompt") or example.get("question")
    output = (
        example.get("output")
        or example.get("response")
        or example.get("answer")
        or example.get("completion")
    )
    if not instruction or not output:
        raise ValueError(
            "Each sample must contain a non-empty messages list or instruction/output style fields"
        )

    user_content = instruction
    extra_input = example.get("input")
    if extra_input:
        user_content = f"{instruction}\n\n{extra_input}"

    messages: list[dict[str, str]] = []
    system_prompt = example.get("system")
    if system_prompt:
        messages.append({"role": "system", "content": str(system_prompt)})
    messages.append({"role": "user", "content": str(user_content)})
    messages.append({"role": "assistant", "content": str(output)})
    return messages


def _render_training_texts(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
) -> tuple[str, str]:
    if messages[-1]["role"] != "assistant":
        raise ValueError("The last message must be from the assistant")

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )
    return prompt_text, full_text


def _tokenize_example(
    example: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    config: TrainConfig,
) -> dict[str, Any]:
    messages = _build_messages(example)
    prompt_text, full_text = _render_training_texts(tokenizer, messages)

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=config.max_seq_length,
    )["input_ids"]
    full_tokens = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=config.max_seq_length,
    )

    input_ids = full_tokens["input_ids"]
    labels = list(input_ids)
    if config.assistant_only_loss:
        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [-100] * prompt_len

    return {
        "input_ids": input_ids,
        "attention_mask": full_tokens["attention_mask"],
        "labels": labels,
    }


def load_sft_datasets(
    config: TrainConfig,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[Dataset, Dataset | None]:
    data_files: dict[str, str] = {"train": config.train_file}
    if config.eval_file:
        data_files["eval"] = config.eval_file

    raw_datasets: DatasetDict = load_dataset("json", data_files=data_files)
    if config.eval_file:
        train_dataset = raw_datasets["train"]
        eval_dataset = raw_datasets["eval"]
    else:
        split = raw_datasets["train"].train_test_split(
            test_size=config.validation_split,
            seed=config.seed,
        )
        train_dataset = split["train"]
        eval_dataset = split["test"]

    train_dataset = train_dataset.filter(_is_supported_example)
    eval_dataset = eval_dataset.filter(_is_supported_example)

    if len(train_dataset) == 0:
        raise ValueError(
            "No valid training samples were found. Each row needs either a non-empty messages list or instruction/output fields."
        )
    if len(eval_dataset) == 0:
        raise ValueError(
            "No valid evaluation samples were found. Each row needs either a non-empty messages list or instruction/output fields."
        )

    train_dataset = train_dataset.map(
        lambda sample: _tokenize_example(sample, tokenizer, config),
        remove_columns=train_dataset.column_names,
    )
    eval_dataset = eval_dataset.map(
        lambda sample: _tokenize_example(sample, tokenizer, config),
        remove_columns=eval_dataset.column_names,
    )

    train_dataset = train_dataset.filter(
        lambda sample: any(label != -100 for label in sample["labels"])
    )
    eval_dataset = eval_dataset.filter(
        lambda sample: any(label != -100 for label in sample["labels"])
    )

    return train_dataset, eval_dataset


@dataclass
class SFTDataCollator:
    tokenizer: PreTrainedTokenizerBase

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            [
                {
                    "input_ids": feature["input_ids"],
                    "attention_mask": feature["attention_mask"],
                }
                for feature in features
            ],
            padding=True,
            return_tensors="pt",
        )
        max_length = batch["input_ids"].shape[1]
        labels = []
        for feature in features:
            padded_labels = list(feature["labels"]) + [-100] * (max_length - len(feature["labels"]))
            labels.append(padded_labels)
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch
