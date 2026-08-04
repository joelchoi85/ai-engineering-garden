---
title: PEFT
tags:
  - LLM
  - 개념
aliases:
  - LoRA
  - QLoRA
  - Parameter-Efficient Fine-Tuning
publish: true
---

**Parameter-Efficient Fine-Tuning** — 원본 [[LLM]] 가중치는 얼려두고 **아주 작은 추가 파라미터만 학습**하는 [[파인튜닝]] 계열. 7B 모델 전체 학습이 수십 GB를 먹는 문제를 정면으로 푼다.

## LoRA의 아이디어

가중치 갱신량 $\Delta W$가 사실은 **저차원(low-rank)** 이라고 가정한다. 큰 행렬 하나를 학습하는 대신 얇은 두 행렬의 곱으로 근사한다.

$$W' = W + \Delta W = W + BA \quad (B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll d)$$

$W$는 얼린 채 $A, B$만 학습한다. $r=8$이면 학습 파라미터가 **전체의 0.1% 수준**으로 줄어든다([[행렬곱]] 참고).

효과:
- VRAM·학습 시간 대폭 절감
- 결과물이 수십 MB짜리 어댑터 파일 → 과제별로 여러 개 만들어 **갈아 끼우기** 가능
- 추론 시 $BA$를 $W$에 합쳐버리면(merge) 지연 시간 증가가 0

**QLoRA** = 원본을 4bit [[양자화]]로 얼리고 그 위에 LoRA. 소비자용 GPU 한 장에서 7B 파인튜닝이 가능해진 조합.

## 실습

```python
from peft import LoraConfig, get_peft_model, TaskType

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                      # 랭크. 8~64. 크면 표현력↑ 메모리↑
    lora_alpha=16,            # 스케일. 보통 r의 2배
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],   # 어텐션의 Query/Value에 주로 붙인다
)

model = get_peft_model(base_model, config)
model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.062
```

`target_modules`가 [[Query Key Value]]의 Q·V인 이유는, 어텐션에서 "무엇을 볼지"를 정하는 부분이라 적은 파라미터로 행동을 크게 바꿀 수 있어서다.

학습 후 저장·로드는 어댑터만:

```python
model.save_pretrained("./adapter")            # 수십 MB

from peft import PeftModel
merged = PeftModel.from_pretrained(base_model, "./adapter")
merged = merged.merge_and_unload()            # 추론용으로 원본에 합치기
```

## 4bit 양자화와 함께 (QLoRA)

```python
from transformers import BitsAndBytesConfig

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
base = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto")
```

관련: [[파인튜닝]] · [[양자화]] · [[LLM]] · [[Hugging Face]] · [[전이 학습]]
