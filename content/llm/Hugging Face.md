---
title: Hugging Face
tags:
  - LLM
  - 도구
  - 개념
aliases:
  - transformers
  - 허깅페이스
publish: true
---

사전학습 모델·데이터셋·토크나이저를 **한 줄로 내려받아 쓰게 해주는** 생태계. [[전이 학습]]이 실무 기본기가 된 이유의 절반은 이 저장소 덕분이다.

## 구성요소

| 패키지 | 역할 |
|---|---|
| `transformers` | 모델·토크나이저 로드, 학습, 추론 |
| `datasets` | 대용량 데이터셋 로드/전처리 (메모리 밖 스트리밍) |
| `tokenizers` | 빠른 [[토큰화]] 구현 |
| `accelerate` | GPU/분산 학습 추상화 |
| `peft` | [[PEFT]] (LoRA 등) |
| `Hub` | 모델·데이터 저장소 (git 기반) |

## 3줄 추론: pipeline

```python
from transformers import pipeline

clf = pipeline("sentiment-analysis", model="beomi/KcELECTRA-base-v2022")
print(clf("배송이 빨라서 좋았어요"))
# [{'label': 'positive', 'score': 0.98}]
```

`pipeline`은 토큰화 → 모델 → 후처리를 한 번에 묶어준다. 프로토타입엔 이걸로 충분하다.

## 직접 다루기: AutoClass

세밀한 제어가 필요하면 토크나이저와 모델을 따로 잡는다.

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "klue/roberta-base"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)

batch = tok(["문장 1", "문장 2"], padding=True, truncation=True, return_tensors="pt")

model.eval()                                  # [[model.eval과 no_grad]]
with torch.no_grad():
    logits = model(**batch).logits
probs = torch.softmax(logits, dim=-1)         # [[Softmax]]
```

- `AutoModelFor...` 접미사가 **머리(head)** 를 정한다: `SequenceClassification`(문장 분류), `TokenClassification`(개체명), `CausalLM`(생성), `QuestionAnswering`.
- 사전학습 몸통은 그대로 두고 머리만 새로 붙여 학습하는 것 — [[전이 학습]] 그 자체다. 그래서 처음 로드하면 "새로 초기화된 가중치가 있다"는 경고가 뜬다(정상).

## 메모리 아끼기

```python
model = AutoModelForCausalLM.from_pretrained(
    name,
    torch_dtype=torch.float16,     # 절반 정밀도 → VRAM 절반
    device_map="auto",             # 여러 GPU/CPU에 자동 배치
)
```

더 줄이려면 [[양자화]](4bit/8bit)를 쓴다.

관련: [[LLM]] · [[토큰화]] · [[PEFT]] · [[파인튜닝]] · [[전이 학습]]
