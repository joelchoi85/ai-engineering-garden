---
title: Cross-Attention
tags:
  - NLP
  - 개념
aliases:
  - 교차 어텐션
  - Encoder-Decoder Attention
publish: true
---

**Query는 한쪽에서, Key·Value는 다른 쪽에서** 가져오는 [[Attention]]. [[Self-Attention]]이 문장이 자기를 보는 것이라면, 이쪽은 **두 시퀀스를 잇는** 다리다.

$$\text{CrossAttn}(X, Y) = \text{Attention}(\underbrace{XW_Q}_{\text{내가 찾는 것}},\ \underbrace{YW_K, YW_V}_{\text{상대가 가진 것}})$$

## 어디에 있나

[[Transformer]] Decoder 블록의 가운데 층이다. Decoder가 지금까지 생성한 문장(Query)이, Encoder가 만든 입력 표현(Key·Value)에서 필요한 부분을 골라온다.

번역으로 보면 "지금 프랑스어 단어를 하나 만들려는데, 영어 원문의 어디를 봐야 하지?"에 답하는 부분. [[Seq2Seq]] + [[Attention]]이 하던 일을 그대로 물려받은 자리다.

| | Self-Attention | Cross-Attention |
|---|---|---|
| Q 출처 | 자기 시퀀스 | 자기 시퀀스 (Decoder) |
| K, V 출처 | 자기 시퀀스 | **상대 시퀀스** (Encoder) |
| 점수 행렬 크기 | $L \times L$ | $L_{dec} \times L_{enc}$ |
| [[Causal Mask]] | Decoder에선 필요 | **불필요** — 입력 전체를 봐도 컨닝이 아니다 |
| 역할 | 문맥 이해 | 두 시퀀스 정렬 |

마스크가 필요 없다는 점이 헷갈리기 쉬운데, 번역할 원문은 이미 전부 주어진 정보라 미래랄 게 없다.

## 구현

Query만 다른 텐서를 넘기면 끝이다.

```python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)

dec = torch.randn(2, 7, 512)      # 디코더 상태 (생성 중인 문장, 길이 7)
enc = torch.randn(2, 12, 512)     # 인코더 출력 (입력 문장, 길이 12)

out, attn = mha(query=dec, key=enc, value=enc)     # ← 여기가 전부
print(out.shape, attn.shape)      # torch.Size([2, 7, 512]) torch.Size([2, 7, 12])
```

`attn`이 $7 \times 12$ — **출력 위치 × 입력 위치**의 정렬 행렬이다. 이걸 히트맵으로 그리면 번역 정렬이 보인다.

Decoder 블록 안에서의 순서:

```python
def decoder_block(x, memory, causal_mask):
    x = x + self_attn(norm1(x), causal_mask)          # 1. 자기가 만든 것 돌아보기 (마스킹 O)
    x = x + cross_attn(q=norm2(x), kv=memory)         # 2. 입력 참조하기 (마스킹 X)
    x = x + ffn(norm3(x))                              # 3. 가공하기
    return x
```

## Self-Attention만 쓰는 모델은?

GPT 같은 Decoder-only [[GPT와 BERT|모델]]에는 Cross-Attention이 없다. Encoder가 없으니 참조할 상대 시퀀스도 없다 — 입력과 출력을 그냥 한 줄로 이어붙이고 Self-Attention으로 처리한다. 그래서 현대 [[LLM]]의 프롬프트는 "입력"이 아니라 "이미 생성된 앞부분"으로 취급된다.

## 멀티모달의 연결부

Cross-Attention의 진짜 쓰임새는 지금 오히려 넓어졌다. Q와 K·V가 **같은 종류일 필요가 없기** 때문이다.

- **Stable Diffusion** — 이미지 잠재변수가 Q, 텍스트 임베딩이 K·V. 프롬프트가 그림에 반영되는 통로가 정확히 여기다([[Stable Diffusion]]).
- **비전-언어 모델** — 텍스트가 Q, 이미지 패치가 K·V.

"서로 다른 두 표현 공간을 잇는 범용 접착제"로 이해하면 응용이 잘 보인다.

관련: [[Self-Attention]] · [[Attention]] · [[Transformer]] · [[Seq2Seq]] · [[Stable Diffusion]]
