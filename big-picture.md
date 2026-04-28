# Big Picture

This repository is a small CLI-based fine-tuning pipeline for `Qwen/Qwen3.5-9B-Base`.
It is not a service or web application. The main product is a training script that loads
JSONL SFT data, prepares a Qwen chat-formatted dataset, applies LoRA or QLoRA, trains with
`transformers.Trainer`, and saves adapters, metrics, logs, checkpoints, config, and one sample
response.

## Architecture Overview

```mermaid
flowchart TD
    A["main.py<br/>CLI entrypoint"] --> B["src/config.py<br/>parse CLI into TrainConfig"]
    B --> C["src/train.py<br/>orchestrates full run"]

    C --> D["src/utils.py<br/>run dir, logging, seed, config save"]
    C --> E["src/model.py<br/>tokenizer + QLoRA/LoRA model"]
    C --> F["src/data.py<br/>JSONL loading, chat formatting, tokenization"]
    C --> G["src/trainer.py<br/>AccuracyTrainer"]
    C --> H["src/callbacks.py<br/>logs + dashboard events"]
    H --> I["src/tui.py<br/>Rich + plotext dashboard"]

    E --> J["Transformers + PEFT + bitsandbytes"]
    F --> K["Hugging Face datasets"]
    G --> L["transformers.Trainer"]

    L --> M["outputs/{run_name}/checkpoints"]
    C --> N["outputs/{run_name}/adapter"]
    C --> O["outputs/{run_name}/metrics.json"]
    C --> P["src/infer.py<br/>sample generation"]
    P --> Q["outputs/{run_name}/samples/sample_response.txt"]
```

## Runtime Flow

```mermaid
sequenceDiagram
    participant User
    participant Main as main.py
    participant Config as src/config.py
    participant Train as src/train.py
    participant Data as src/data.py
    participant Model as src/model.py
    participant Trainer as AccuracyTrainer
    participant Outputs as outputs/

    User->>Main: uv run python main.py --train-file ...
    Main->>Config: parse_args()
    Config-->>Main: TrainConfig
    Main->>Train: run_training(config)

    Train->>Outputs: create run dir, logs, samples, config.json
    Train->>Model: load_tokenizer(config)
    Train->>Data: load_sft_datasets(config, tokenizer)
    Data-->>Train: train_dataset, eval_dataset

    Train->>Model: load_model(config)
    Model-->>Train: PEFT LoRA/QLoRA model

    Train->>Trainer: construct AccuracyTrainer(...)
    Train->>Trainer: train(resume_from_checkpoint=...)
    Trainer->>Outputs: checkpoints

    Train->>Outputs: adapter + tokenizer
    Train->>Trainer: evaluate()
    Train->>Outputs: metrics.json
    Train->>Outputs: sample_response.txt when sample_prompt is set
```

## Data Flow

```mermaid
flowchart LR
    A["train/eval JSONL"] --> B["load_dataset('json')"]
    B --> C["filter supported rows"]
    C --> D["build messages<br/>messages or instruction style"]
    D --> E["tokenizer.apply_chat_template"]
    E --> F["tokenize prompt and full text"]
    F --> G["mask prompt labels as -100<br/>assistant-only loss by default"]
    G --> H["filter rows with no trainable labels"]
    H --> I["SFTDataCollator pads batch"]
    I --> J["AccuracyTrainer / Trainer"]
```

## Korean Call-Center Workflow

```mermaid
flowchart LR
    A["Policy/FAQ seed<br/>data/policies/finance_callcenter_seed.json"] --> B["scripts/build_callcenter_dataset.py"]
    B --> C["SFT train/eval JSONL<br/>data/callcenter/finance_train.jsonl<br/>data/callcenter/finance_eval.jsonl"]
    B --> D["Test JSONL<br/>data/callcenter/finance_test.jsonl"]
    C --> E["main.py QLoRA SFT"]
    E --> F["Adapter<br/>outputs/{run_name}/adapter"]
    D --> G["scripts/evaluate_test.py"]
    F --> G
    G --> H["Offline report<br/>outputs/eval_reports/*.json"]
```

## Module Map

- `main.py`: Thin CLI entry point. It parses config and starts training.
- `src/config.py`: Central place for training knobs such as model name, LoRA params,
  precision, batch size, checkpoint settings, TUI/TensorBoard mode, token accuracy, and sample prompt.
- `src/train.py`: Main orchestration layer. It wires tokenizer loading, dataset prep,
  model loading, `TrainingArguments`, `AccuracyTrainer`, adapter saving, metrics, and sample generation.
- `src/data.py`: Dataset loading and preprocessing. It supports both `messages` and
  `instruction` / `prompt` / `question` plus `output` / `response` / `answer` / `completion`
  style JSONL rows, applies the tokenizer chat template, tokenizes examples, and masks prompt
  tokens when assistant-only loss is enabled.
- `src/model.py`: Model and tokenizer loading. It configures 4-bit loading when QLoRA is
  enabled, sets dtype, prepares the model for k-bit training, and applies PEFT LoRA adapters.
- `src/trainer.py`: Extends `Trainer` with assistant-token accuracy tracking for train/eval logs.
- `src/callbacks.py`: Logs progress, metrics, checkpoint saves, evaluation events, and total elapsed time.
- `src/tui.py`: Renders the live terminal dashboard with Rich and plotext when stdout is interactive.
- `src/infer.py`: Runs deterministic post-training sample generation and strips hidden-reasoning text.
- `src/callcenter.py`: Shared call-center helpers for validation, PII detection, quality flags, and JSONL I/O.
- `src/utils.py`: Prepares output directories, logging, random seed, saved config, and metrics.
- `scripts/build_callcenter_dataset.py`: Builds the call-center train/eval/test JSONL files from seed policy data.
- `scripts/validate_callcenter_data.py`: Validates call-center train/eval/test JSONL files.
- `scripts/evaluate_test.py`: Generates baseline and optional adapter responses, then writes an offline JSON report.

## Important Design Idea

`src/train.py` is the conductor. The other modules each own one narrow responsibility:
configuration, data preparation, model construction, metric tracking, logging/artifacts,
dashboard rendering, or sample generation. This keeps `main.py` small and makes changes easier
to localize.

For example:

- Dataset behavior should usually change in `src/data.py`.
- Model loading, LoRA, QLoRA, or tokenizer behavior should usually change in `src/model.py`.
- CLI flags and default hyperparameters should usually change in `src/config.py`.
- Overall workflow changes should usually happen in `src/train.py`.
- Call-center dataset validation and report scoring should usually change in `src/callcenter.py`
  or `scripts/evaluate_test.py`.

## Source vs Runtime Artifacts

The source-code side of the repo is small:

```text
main.py
src/
scripts/
data/
README.md
AGENTS.md
big-picture.md
prd.md
pyproject.toml
uv.lock
```

The runtime/artifact side can become large:

```text
outputs/{run_name}/checkpoints/
outputs/{run_name}/adapter/
outputs/{run_name}/logs/train.log
outputs/{run_name}/logs/events.out.tfevents.*
outputs/{run_name}/config.json
outputs/{run_name}/metrics.json
outputs/{run_name}/samples/sample_response.txt
outputs/eval_reports/*.json
```

`outputs/`, `.venv/`, Python bytecode, and ruff cache files are ignored by `.gitignore`.
