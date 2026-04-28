from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    model_name_or_path: str = "Qwen/Qwen3.5-9B-Base"
    train_file: str = ""
    eval_file: str | None = None
    output_dir: str = "outputs"
    run_name: str = "qwen35_9b_base_qlora"
    max_seq_length: int = 4096
    validation_split: float = 0.02
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    num_train_epochs: float = 3.0
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    save_total_limit: int = 2
    seed: int = 42
    precision: str = "bf16"
    use_4bit: bool = True
    gradient_checkpointing: bool = True
    trust_remote_code: bool = False
    assistant_only_loss: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    resume_from_checkpoint: str | None = None
    sample_prompt: str | None = "한국어로 적금과 예금의 차이를 간단히 설명해줘."
    sample_system_prompt: str | None = None
    max_new_tokens: int = 256
    tui: bool = True
    token_accuracy: bool = True
    use_tensorboard: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _add_bool_argument(
    parser: argparse.ArgumentParser,
    name: str,
    default: bool,
    help_text: str,
) -> None:
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help_text)
    group.add_argument(
        f"--no-{name}",
        dest=dest,
        action="store_false",
        help=f"Disable {help_text.lower()}",
    )
    parser.set_defaults(**{dest: default})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PyTorch fine-tuning scaffold for Qwen3.5-9B-Base"
    )
    parser.add_argument("--model-name-or-path", default=TrainConfig.model_name_or_path)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--output-dir", default=TrainConfig.output_dir)
    parser.add_argument("--run-name", default=TrainConfig.run_name)
    parser.add_argument("--max-seq-length", type=int, default=TrainConfig.max_seq_length)
    parser.add_argument("--validation-split", type=float, default=TrainConfig.validation_split)
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=TrainConfig.per_device_train_batch_size,
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=TrainConfig.per_device_eval_batch_size,
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=TrainConfig.gradient_accumulation_steps,
    )
    parser.add_argument("--learning-rate", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--warmup-ratio", type=float, default=TrainConfig.warmup_ratio)
    parser.add_argument("--num-train-epochs", type=float, default=TrainConfig.num_train_epochs)
    parser.add_argument("--logging-steps", type=int, default=TrainConfig.logging_steps)
    parser.add_argument("--save-steps", type=int, default=TrainConfig.save_steps)
    parser.add_argument("--eval-steps", type=int, default=TrainConfig.eval_steps)
    parser.add_argument("--save-total-limit", type=int, default=TrainConfig.save_total_limit)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp16"),
        default=TrainConfig.precision,
    )
    parser.add_argument("--lora-r", type=int, default=TrainConfig.lora_r)
    parser.add_argument("--lora-alpha", type=int, default=TrainConfig.lora_alpha)
    parser.add_argument("--lora-dropout", type=float, default=TrainConfig.lora_dropout)
    parser.add_argument("--target-modules", default=TrainConfig.target_modules)
    parser.add_argument("--resume-from-checkpoint", default=TrainConfig.resume_from_checkpoint)
    parser.add_argument("--sample-prompt", default=TrainConfig.sample_prompt)
    parser.add_argument("--sample-system-prompt", default=TrainConfig.sample_system_prompt)
    parser.add_argument("--max-new-tokens", type=int, default=TrainConfig.max_new_tokens)
    _add_bool_argument(parser, "use-4bit", TrainConfig.use_4bit, "Enable 4-bit QLoRA loading")
    _add_bool_argument(
        parser,
        "gradient-checkpointing",
        TrainConfig.gradient_checkpointing,
        "Enable gradient checkpointing",
    )
    _add_bool_argument(
        parser,
        "trust-remote-code",
        TrainConfig.trust_remote_code,
        "Enable trust_remote_code when loading the model",
    )
    _add_bool_argument(
        parser,
        "assistant-only-loss",
        TrainConfig.assistant_only_loss,
        "Train only on assistant response tokens",
    )
    _add_bool_argument(
        parser,
        "tui",
        TrainConfig.tui,
        "Show a live terminal dashboard",
    )
    _add_bool_argument(
        parser,
        "token-accuracy",
        TrainConfig.token_accuracy,
        "Calculate assistant-token accuracy during training/eval",
    )
    _add_bool_argument(
        parser,
        "use-tensorboard",
        TrainConfig.use_tensorboard,
        "Enable TensorBoard logging",
    )
    return parser


def parse_args() -> TrainConfig:
    parser = build_parser()
    args = parser.parse_args()
    
    if args.use_tensorboard:
        args.tui = False
        
    return TrainConfig(**vars(args))