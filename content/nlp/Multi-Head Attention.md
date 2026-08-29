---
title: Multi-Head Attention
tags:
  - NLP
  - 개념
aliases:
  - 멀티헤드
  - MHA
  - Multi-Head Self-Attention
publish: true
---

[[Attention]]을 여러 개 병렬로 돌리는 것. [[Transformer]] 블록의 핵심 부품.

## 왜 나누는가

헤드 하나는 [[Softmax]]를 한 번 통과하므로 **한 종류의 관계에만 집중**하게 된다. 그런데 문장 속 관계는 여러 겹이다 — 문법(주어↔동사), 의미(형용사↔명사), 지시(대명사가 누구를), 위치(바로 앞 토큰). 가중치 분포 하나로 이걸 다 담으면 서로를 희석시킨다.

해법: $d_{model}$ 차원을 $h$개의 부분공간으로 **쪼개** 각 헤드가 서로 다른 관점으로 어텐션을 수행하고, 결과를 이어붙인 뒤 한 번 더 선형변환한다.

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O, \qquad \text{head}_i = \text{Attention}(XW_Q^i, XW_K^i, XW_V^i)$$

## 공짜라는 점이 중요하다

$d_{head} = d_{model} / h$ 이므로 **연산량이 단일 헤드와 거의 같다.** 8개 헤드를 쓴다고 8배 비싸지지 않는다. 차원을 넓히는 대신 나눠 쓰는 것뿐이라, 표현력을 거의 무료로 얻는 셈이다.

원논문 기준 $d_{model}=512$, $h=8$ → 헤드당 64차원. 헤드 수를 늘려도 $d_{head}=64$ 근처를 유지하는 게 관례다(너무 작으면 헤드 하나가 표현력을 잃는다).

## 마지막 $W_O$의 역할

각 헤드는 자기 부분공간에서만 정보를 봤다. 이어붙이기만 하면 헤드들이 서로 섞이지 않은 채 남는다. $W_O$가 헤드 간 정보를 통합해 다음 층이 쓸 하나의 표현으로 되돌린다 — 빼먹으면 안 되는 부품.

## 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)      # 헤드별 행렬을 하나로 합쳐 둔 것
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)   # (B, h, L, d_k)

    def forward(self, q, k, v, mask=None):
        B, Lq, _ = q.shape

        Q, K, V = self.split(self.w_q(q)), self.split(self.w_k(k)), self.split(self.w_v(v))

        scores = Q @ K.transpose(-2, -1) / self.d_k ** 0.5       # (B, h, Lq, Lk)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        out = attn @ V                                            # (B, h, Lq, d_k)
        out = out.transpose(1, 2).contiguous().view(B, Lq, -1)    # 헤드 concat
        return self.w_o(out), attn


mha = MultiHeadAttention(512, 8)
x = torch.randn(2, 10, 512)
out, attn = mha(x, x, x)                     # Q=K=V → Multi-Head Self-Attention
print(out.shape, attn.shape)                 # torch.Size([2, 10, 512]) torch.Size([2, 8, 10, 10])
```

포인트 두 가지:

- **`w_q`가 하나뿐인 이유** — 헤드별 작은 행렬 $h$개를 따로 두는 대신, 큰 행렬 하나로 계산하고 `view`로 쪼갠다. 수학적으로 동일하면서 [[행렬곱]] 호출이 한 번이라 훨씬 빠르다.
- **`transpose(1, 2)` 두 번** — `(B, L, h, d_k)` → `(B, h, L, d_k)`로 헤드를 배치 축 쪽으로 보내야 헤드마다 독립적으로 어텐션이 계산된다. 끝나면 되돌려서 이어붙인다.

`attn`의 shape `(2, 8, 10, 10)` = 배치 2 × **헤드 8개 각각의** 10×10 관계 행렬.

## PyTorch 기본 구현

```python
mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
out, weights = mha(x, x, x)                       # Q, K, V 순서
print(out.shape, weights.shape)                   # (2,10,512), (2,10,10) — 헤드 평균
```

`batch_first=True`를 빼먹으면 입력을 `(L, B, D)`로 해석한다 — 조용히 틀린 결과가 나오는 흔한 함정.

## 헤드가 실제로 배우는 것

BERT 분석 연구들을 보면 헤드마다 역할이 갈린다 — 바로 앞/뒤 토큰만 보는 헤드, 같은 단어끼리 잇는 헤드, 구문 의존 관계를 따라가는 헤드, 그리고 아무것도 안 하는 것처럼 보이는 헤드. 실제로 학습된 모델에서 상당수 헤드를 잘라내도 성능이 거의 안 떨어진다는 결과도 있다(가지치기의 근거).

## 추론 최적화: MQA / GQA

생성 시에는 이전 K·V를 캐싱해두는데(KV cache), 헤드가 많으면 이 캐시가 메모리를 크게 먹는다. 그래서 최신 [[LLM]]은 Query 헤드는 여럿이되 **Key·Value 헤드는 공유**한다.

- **MQA (Multi-Query)** — K·V 헤드 1개
- **GQA (Grouped-Query)** — K·V 헤드를 그룹당 1개 (품질과 메모리의 절충, 현재 주류)

관련: [[Self-Attention]] · [[Attention]] · [[Query Key Value]] · [[Transformer]] · [[Feed-Forward Network]]
