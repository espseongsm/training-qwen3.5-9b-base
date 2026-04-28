# Project: Qwen3.5-9B-Base Fine-Tuning

## 1. Overview
`training-qwen3.5` is a CLI-based supervised fine-tuning scaffold for
`Qwen/Qwen3.5-9B-Base`.

The current implementation focuses on a small, reproducible PyTorch pipeline:

- load local JSONL SFT data
- format data with the Qwen chat template
- train LoRA or QLoRA adapters with `transformers.Trainer`
- track loss and optional assistant-token accuracy
- save checkpoints, adapter weights, config, logs, metrics, and one sample response
- provide a Korean financial call-center prototype dataset and offline comparison script

This repository is not a serving system or web application.

## 2. Current Scope
Included:

- CLI training entry point through `main.py`
- argument parsing into `TrainConfig`
- JSONL dataset loading for `messages` and instruction-style records
- Qwen chat-template tokenization
- assistant-only loss masking by default
- LoRA and 4-bit QLoRA model setup through PEFT and bitsandbytes
- `Trainer`-based train/eval loop
- optional token-accuracy metrics through `AccuracyTrainer`
- live terminal dashboard through Rich and plotext
- optional TensorBoard logging
- deterministic post-training sample generation
- Korean financial call-center sample data generation, validation, and test-set evaluation

Not included:

- RLHF, DPO, GRPO, or other preference-optimization workflows
- production serving
- adapter merge/export as a merged full model
- multi-node orchestration
- automatic data collection

## 3. Technical Specification
- **Target model**: `Qwen/Qwen3.5-9B-Base`
- **Training type**: supervised fine-tuning
- **Primary language**: Korean
- **Package manager**: `uv`
- **Runtime**: Python `>=3.12`
- **Local version**: `.python-version` currently pins `3.12`
- **Main entry point**: `main.py`
- **Default precision**: `bf16`
- **Alternative precision**: `fp16`
- **Default adapter method**: 4-bit QLoRA
- **Checkpoint format**: PEFT adapter artifacts and safetensors where provided by dependencies
- **Default optimizer**: `paged_adamw_8bit`
- **Scheduler**: cosine

Runtime dependencies from `pyproject.toml`:

- `accelerate`
- `bitsandbytes`
- `datasets`
- `peft`
- `plotext`
- `rich`
- `safetensors`
- `tensorboard`
- `textual`
- `torch`
- `transformers`

Development dependency:

- `ruff`

## 4. Default Training Configuration
Defaults are defined in `src/config.py`.

- `model_name_or_path=Qwen/Qwen3.5-9B-Base`
- `output_dir=outputs`
- `run_name=qwen35_9b_base_qlora`
- `max_seq_length=4096`
- `validation_split=0.02`
- `per_device_train_batch_size=1`
- `per_device_eval_batch_size=1`
- `gradient_accumulation_steps=16`
- `learning_rate=1e-4`
- `weight_decay=0.01`
- `warmup_ratio=0.03`
- `num_train_epochs=3.0`
- `logging_steps=10`
- `save_steps=200`
- `eval_steps=200`
- `save_total_limit=2`
- `seed=42`
- `precision=bf16`
- `use_4bit=true`
- `gradient_checkpointing=true`
- `assistant_only_loss=true`
- `token_accuracy=true`
- `use_tensorboard=false`
- `tui=true`
- `lora_r=32`
- `lora_alpha=64`
- `lora_dropout=0.05`
- `target_modules=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`

When `--use-tensorboard` is enabled, the parser disables the live TUI so TensorBoard logging is
the primary live reporting path.

## 5. Dataset Requirements
Training and evaluation data are JSONL files. Each row must be one supported training sample.

Supported `messages` format:

```json
{"messages":[
  {"role":"system","content":"당신은 금융 상담 어시스턴트입니다."},
  {"role":"user","content":"적금과 예금의 차이를 알려줘."},
  {"role":"assistant","content":"적금은 매달 일정 금액을 넣는 상품이고, 예금은 목돈을 한 번에 맡기는 상품입니다."}
]}
```

Supported instruction-style format:

```json
{"instruction":"적금과 예금의 차이를 설명해라.","input":"","output":"적금은 매달 일정 금액을 넣는 상품이고, 예금은 목돈을 한 번에 맡기는 상품입니다."}
```

Instruction-style aliases supported by `src/data.py`:

- prompt field: `instruction`, `prompt`, or `question`
- answer field: `output`, `response`, `answer`, or `completion`
- optional system field: `system`

If `--eval-file` is omitted, the training file is split using `validation_split`.
Rows that do not match a supported format are filtered out. After tokenization, rows with no
trainable labels are also filtered out.

## 6. Prompt Formatting and Labels
The tokenizer's `apply_chat_template` is the single formatting path.

Training text is rendered twice:

- prompt-only text from all messages except the final assistant response
- full prompt plus final assistant response

When `assistant_only_loss=true`, labels covering the prompt region are set to `-100`.
This keeps loss focused on assistant response tokens. `--no-assistant-only-loss` trains on all
tokens.

## 7. Runtime Flow
```mermaid
flowchart LR
    A["main.py"] --> B["src/config.py<br/>parse_args"]
    B --> C["src/train.py<br/>run_training"]
    C --> D["src/utils.py<br/>run dir, logging, seed, config"]
    C --> E["src/model.py<br/>tokenizer + LoRA/QLoRA model"]
    C --> F["src/data.py<br/>JSONL + chat template + labels"]
    C --> G["src/trainer.py<br/>AccuracyTrainer"]
    G --> H["transformers.Trainer"]
    H --> I["outputs/{run_name}/checkpoints"]
    C --> J["outputs/{run_name}/adapter"]
    C --> K["outputs/{run_name}/metrics.json"]
    C --> L["src/infer.py<br/>sample_response.txt"]
```

## 8. Project Files
- `main.py`: thin CLI entry point
- `pyproject.toml`: project metadata, runtime dependencies, dev dependency, ruff line length
- `uv.lock`: locked dependency graph
- `.python-version`: local Python version
- `README.md`: user-facing installation, training, and evaluation instructions
- `AGENTS.md`: coding-agent behavior guidance for this repository
- `big-picture.md`: architecture overview
- `prd.md`: current product and implementation requirements
- `src/config.py`: `TrainConfig` and CLI flags
- `src/data.py`: dataset loading, message construction, tokenization, label masking, collator
- `src/model.py`: tokenizer/model loading, dtype, 4-bit config, LoRA setup
- `src/train.py`: run orchestration and `TrainingArguments`
- `src/trainer.py`: assistant-token accuracy support
- `src/callbacks.py`: logging and dashboard callback hooks
- `src/tui.py`: Rich/plotext live training dashboard
- `src/infer.py`: post-training sample generation
- `src/callcenter.py`: call-center validation, PII checks, hidden-reasoning cleanup helpers
- `src/utils.py`: output directories, logging, seed, config/metrics saving
- `scripts/build_callcenter_dataset.py`: build call-center train/eval/test JSONL files
- `scripts/validate_callcenter_data.py`: validate call-center JSONL files
- `scripts/evaluate_test.py`: compare baseline and adapter responses on the call-center test set
- `data/train.jsonl`, `data/eval.jsonl`: small smoke-test data
- `data/callcenter/*.jsonl`: generated call-center train/eval/test data
- `data/policies/finance_callcenter_seed.json`: sample policy/FAQ seed data

## 9. Outputs
Each run writes under `outputs/{run_name}/`.

- `checkpoints/`: Trainer checkpoints
- `adapter/`: PEFT adapter and tokenizer artifacts
- `logs/train.log`: text training log
- `logs/`: TensorBoard event files when enabled
- `config.json`: serialized `TrainConfig`
- `metrics.json`: final evaluation metrics
- `samples/sample_response.txt`: optional deterministic sample generation

`outputs/` is ignored by `.gitignore`.

## 10. Korean Financial Call-Center Prototype
The call-center workflow is implemented as an offline SFT prototype.

```mermaid
flowchart LR
    A["data/policies/finance_callcenter_seed.json"] --> B["scripts/build_callcenter_dataset.py"]
    B --> C["data/callcenter/finance_train.jsonl"]
    B --> D["data/callcenter/finance_eval.jsonl"]
    B --> E["data/callcenter/finance_test.jsonl"]
    C --> F["main.py QLoRA SFT"]
    D --> F
    F --> G["outputs/{run_name}/adapter"]
    E --> H["scripts/evaluate_test.py"]
    G --> H
    H --> I["outputs/eval_reports/*.json"]
```

The current validator checks:

- required message shapes
- allowed roles and behavior labels
- non-empty content
- final assistant message for SFT records
- final user message for test records
- expected responses and include/exclude constraints for test records
- common PII patterns
- hidden-reasoning markers

The evaluation script generates baseline responses and, when an adapter path is provided,
adapter responses. It writes a JSON report with per-record responses and automatic checks for
format, required text, forbidden text, hidden reasoning, excessive length, and PII.

## 11. Verification
Useful commands:

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run python scripts/validate_callcenter_data.py
uv run python main.py --help
```

Training smoke command:

```bash
uv run python main.py \
  --train-file data/train.jsonl \
  --eval-file data/eval.jsonl \
  --run-name qwen35-9b-korean-sft-smoke \
  --no-tui
```

Call-center test-report command:

```bash
uv run python scripts/evaluate_test.py \
  --test-file data/callcenter/finance_test.jsonl \
  --adapter-path outputs/qwen35-finance-callcenter-ko-sft-smoke-v2/adapter \
  --output outputs/eval_reports/qwen35-finance-callcenter-ko-sft-smoke-v2.json
```

## 12. Success Criteria
- `main.py --help` works in the uv environment.
- Call-center data validation passes.
- Training can load tokenizer, data, and model, then complete a smoke run on the included data.
- A completed training run writes checkpoints, adapter files, logs, metrics, config, and a sample response.
- Evaluation reports can compare baseline and adapter behavior on `finance_test.jsonl`.
- Documentation names actual files and scripts in the repository.

## 13. Current Risks
- The included datasets are tiny smoke/prototype data and are not production-quality training data.
- The financial policy seed is sample data and must be replaced or reviewed before real use.
- Qwen base checkpoints may expose hidden reasoning unless prompts, training data, and post-processing are handled carefully.
- Long context length and larger batches can still cause CUDA memory pressure.
- The repository currently focuses on adapter training, not merged-model export or serving.
