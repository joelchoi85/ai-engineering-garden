---
title: LLM
tags:
  - LLM
  - 개념
aliases:
  - 대규모 언어 모델
  - Large Language Model
publish: true
---

[[Transformer]] Decoder를 **아주 크게 키우고 아주 많은 텍스트로 사전학습한** 언어 모델. 하는 일 자체는 단순하다 — **다음 토큰 하나를 예측**한다. 그걸 반복하면 글이 나온다(자기회귀, autoregressive).

## 규모가 만든 질적 도약

파라미터·데이터·연산을 함께 키우면 성능이 예측 가능하게 좋아진다(Scaling Law). 어느 규모를 넘어서면 **가르치지 않은 능력**이 나타난다:

- **In-Context Learning** — 가중치를 바꾸지 않고 프롬프트 안의 예시 몇 개만으로 새 과제를 수행(Few-shot).
- **Instruction Following** — "요약해줘"라는 지시를 이해하고 따름.

[[전이 학습]]의 극단이다. 예전엔 과제마다 모델을 새로 학습했지만, 이제는 하나의 큰 모델에 **말로 지시**한다.

## 만들어지는 3단계

1. **사전학습 (Pre-training)** — 인터넷 규모 텍스트로 다음 토큰 예측. 비용의 99%가 여기.
2. **지시 미세조정 (SFT)** — "지시-응답" 쌍으로 [[파인튜닝]]해 대화체로 만든다.
3. **정렬 (RLHF/DPO)** — 사람이 선호하는 답에 보상을 줘 유용하고 안전하게 다듬는다.

우리가 API로 쓰는 모델은 3단계까지 끝난 것이다.

## 3대 제약

| 제약 | 내용 | 대응 |
|---|---|---|
| 컨텍스트 한도 | 한 번에 넣을 수 있는 [[토큰화\|토큰]] 수 상한 | 요약·청킹·[[RAG]] |
| [[할루시네이션]] | 모르는 걸 그럴듯하게 지어냄 | [[RAG]]로 근거 제공 |
| 지식 컷오프 | 학습 시점 이후를 모름 | [[RAG]]·도구 호출 |

셋 다 "**모델을 다시 학습시키지 않고 외부 지식을 붙여서**" 푸는 게 실전의 기본 전략이다.

## 최소 실행 예시

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-0.5B-Instruct"          # 노트북에서도 도는 소형 모델
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

messages = [{"role": "user", "content": "RAG를 한 문장으로 설명해줘"}]
prompt = tok.apply_chat_template(messages, tokenize=False,
                                 add_generation_prompt=True)

inputs = tok(prompt, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=128, do_sample=True, temperature=0.7)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

`generate`가 내부에서 "다음 토큰 예측 → 이어붙이기"를 `max_new_tokens`번 반복한다. 어떤 토큰을 고를지는 [[디코딩 전략]]이 정한다.

관련: [[GPT와 BERT]] · [[프롬프트 엔지니어링]] · [[RAG]] · [[PEFT]] · [[Hugging Face]]
