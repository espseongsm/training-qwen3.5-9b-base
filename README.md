## training-qwen3.5

Minimal PyTorch fine-tuning scaffold for `Qwen/Qwen3.5-9B-Base`.

### What it does
- loads `Qwen/Qwen3.5-9B-Base`
- applies `LoRA` or `QLoRA`
- supports JSONL SFT datasets
- trains with `transformers.Trainer`
- saves adapter weights, logs, metrics, and one sample generation

### Supported dataset formats

`messages` format:

```json
{"messages":[
  {"role":"system","content":"당신은 금융 도우미다."},
  {"role":"user","content":"적금과 예금의 차이를 설명해줘."},
  {"role":"assistant","content":"적금은 매달 일정 금액을 넣는 상품이고, 예금은 목돈을 한 번에 맡기는 상품입니다."}
]}
```

`instruction` format:

```json
{"instruction":"적금과 예금의 차이를 설명해줘.","input":"","output":"적금은 매달 일정 금액을 넣는 상품이고, 예금은 목돈을 한 번에 맡기는 상품입니다."}
```

### Install

```bash
uv sync
```

개발용 린트까지 같이 맞추려면:

```bash
uv sync --group dev
```

### Sample dataset

바로 실행해볼 수 있는 smoke test용 샘플 파일을 넣어두었습니다.

- `data/train.jsonl`
- `data/eval.jsonl`

학습 데이터는 JSONL 한 줄당 하나의 샘플이며, 현재 두 형식을 모두 지원합니다.

- `messages`
- `instruction` / `input` / `output`

### Train

```bash
uv run python main.py \
  --train-file data/train.jsonl \
  --eval-file data/eval.jsonl \
  --run-name qwen35-9b-korean-sft
```

메모리가 빠듯하면 컨텍스트를 줄여서 시작하는 편이 안전합니다.

```bash
uv run python main.py \
  --train-file data/train.jsonl \
  --eval-file data/eval.jsonl \
  --run-name qwen35-9b-korean-sft-smoke \
  --max-seq-length 2048 \
  --gradient-accumulation-steps 8
```

### Useful flags
- `--no-use-4bit`: switch from QLoRA-style loading to LoRA-style loading
- `--no-assistant-only-loss`: train on all tokens instead of only assistant response tokens
- `--no-tui`: disable the live terminal dashboard
- `--no-token-accuracy`: skip assistant-token accuracy metrics for a little less overhead
- `--use-tensorboard`: log metrics to TensorBoard (`outputs/{run_name}/logs`)
- `--precision fp16`: use fp16 instead of bf16
- `--sample-prompt "질문"`: save one post-training sample response

### Live training TUI

대화형 터미널에서 `main.py`를 실행하면 기본으로 주식창 같은 TUI가 뜹니다. 화면 렌더링은
`Rich Live` / `Rich Table` / `Rich Panel` 기반이며, `Textual`도 TUI 스택 의존성으로 포함해두었습니다.
학습 step, epoch, ETA, train/eval loss, assistant-token accuracy, learning rate, grad norm 흐름을
한 화면에서 볼 수 있습니다. loss와 accuracy는 y축, step/epoch은 x축인 time-series line chart로
표시됩니다. 차트 안의 포인트 문자는 모두 같고, train/eval/overlap은 색상으로만 구분합니다.
x축에는 매 1 스텝(step) 간격으로 step tick과 epoch tick label이 함께 표시됩니다. 전체 로그는 계속
`outputs/{run_name}/logs/train.log`에 저장됩니다.

```mermaid
flowchart LR
    A["Trainer logs"] --> B["ProgressCallback"]
    C["AccuracyTrainer"] --> B
    B --> D["TrainingDashboard<br/>Rich Live"]
    B --> E["train.log"]
```

작은 smoke run에서 매 step마다 촘촘히 보고 싶으면 아래처럼 `logging/eval` 간격을 줄이면 됩니다.

```bash
uv run python main.py \
  --train-file data/callcenter/finance_train.jsonl \
  --eval-file data/callcenter/finance_eval.jsonl \
  --run-name qwen35-finance-callcenter-ko-sft-smoke \
  --max-seq-length 2048 \
  --gradient-accumulation-steps 8 \
  --logging-steps 1 \
  --eval-steps 1 \
  --save-steps 1
```

### Korean financial call-center prototype

이 repo에는 금융 고객센터 상담 봇을 위한 offline SFT prototype 흐름도 포함되어 있습니다.
현재 포함된 policy/FAQ seed는 실제 회사 정책이 아니라 개발용 샘플입니다. 실제 학습 전에는
`data/policies/finance_callcenter_seed.json`을 검수된 Policy/FAQ source로 교체하거나 확장하세요.

```mermaid
flowchart LR
    A["Policy/FAQ source"] --> B["build_callcenter_dataset.py"]
    B --> C["SFT train/eval JSONL"]
    B --> D["test JSONL"]
    C --> E["main.py QLoRA SFT"]
    E --> F["adapter"]
    D --> G["evaluate_test.py"]
    F --> G
    G --> H["offline comparison report"]
```

샘플 데이터 생성:

```bash
uv run python scripts/build_callcenter_dataset.py
```

데이터 검증:

```bash
uv run python scripts/validate_callcenter_data.py
```

생성되는 기본 파일:

- `data/callcenter/finance_train.jsonl`
- `data/callcenter/finance_eval.jsonl`
- `data/callcenter/finance_test.jsonl`

H100 기준 첫 smoke training 예시:

```bash
uv run python main.py \
  --train-file data/callcenter/finance_train.jsonl \
  --eval-file data/callcenter/finance_eval.jsonl \
  --run-name qwen35-finance-callcenter-ko-sft-smoke \
  --max-seq-length 2048 \
  --gradient-accumulation-steps 8 \
  --num-train-epochs 2 \
  --sample-prompt "카드를 잃어버렸는데 어떻게 해야 하나요?" \
  --sample-system-prompt "당신은 금융회사 고객센터 상담 봇입니다. 정중하고 간결하게 답변하며, 확인되지 않은 정책은 단정하지 않습니다. 내부 추론이나 생각 과정을 노출하지 말고 고객에게 필요한 최종 답변만 제공합니다."
```

학습 후 test set 비교 report 생성:

```bash
uv run python scripts/evaluate_test.py \
  --test-file data/callcenter/finance_test.jsonl \
  --adapter-path outputs/qwen35-finance-callcenter-ko-sft-smoke/adapter \
  --output outputs/eval_reports/qwen35-finance-callcenter-ko-sft-smoke.json
```

추론 시에는 Qwen chat template의 `enable_thinking=False`를 사용하고, 남아 있는 hidden-reasoning
블록은 후처리로 제거합니다. 자동 검증은 `<think>` 노출, 빈 답변, 과도하게 긴 답변, PII 패턴,
필수 포함/금지 문구를 확인합니다.
최종 acceptance는 report를 기반으로 사람이 baseline 대비 선호도, 정책 준수, 정중하고 간결한
한국어 응답 품질을 함께 검토하는 방식입니다.

### Memory note for Qwen3.5-9B-Base

이 모델은 `1x80GB` 기준에서도 훨씬 다루기 쉬운 편입니다.
현재 기본 설정은 single-GPU QLoRA 시작점으로 아래처럼 잡았습니다.

- `target_modules=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`
- `lora_r=32`
- `lora_alpha=64`
- `max_seq_length=4096`
- `optim=paged_adamw_8bit`

추가로 메모리 단편화가 심하면 아래 환경 변수를 함께 주는 편이 안전합니다.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Recommended first run
1. `uv sync`
2. `uv run python main.py --train-file data/train.jsonl --eval-file data/eval.jsonl --run-name qwen35-9b-korean-sft-smoke`
3. 결과 확인:
   `outputs/qwen35-9b-korean-sft-smoke/logs/train.log`
4. 샘플 응답 확인:
   `outputs/qwen35-9b-korean-sft-smoke/samples/sample_response.txt`

### Outputs
- `outputs/{run_name}/checkpoints/`
- `outputs/{run_name}/adapter/`
- `outputs/{run_name}/logs/train.log`
- `outputs/{run_name}/metrics.json`
- `outputs/{run_name}/samples/sample_response.txt`
