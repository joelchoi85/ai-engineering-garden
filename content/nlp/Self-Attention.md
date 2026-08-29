---
title: Self-Attention
tags:
  - NLP
  - 개념
aliases:
  - 자기 어텐션
publish: true
---

[[Query Key Value|Q·K·V]]를 **같은 문장에서** 뽑아, 문장이 **자기 자신을 보는** [[Attention]]. 입력 토큰들이 서로를 참조해 문맥을 반영한 표현으로 갱신된다.

예: "그 동물은 길을 안 건넜다, 너무 피곤해서. **그것**은…"에서 "그것"의 Query가 "동물"의 Key와 유사도가 높으면 지시 대상을 잡아낸다. 단어끼리 서로 가중치를 매겨 이런 관계를 직접 학습한다.

## 하나의 입력, 세 개의 역할

핵심은 **같은 벡터 $x$를 서로 다른 세 행렬로 사영**해 세 역할을 만든다는 것이다.

$$Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V$$

$W_Q, W_K, W_V$는 학습되는 파라미터다. 같은 단어라도 "질문할 때의 나"와 "질문받을 때의 나"와 "건네줄 내용으로서의 나"가 달라야 하기 때문에 셋으로 나눈다. $W_Q = W_K$로 묶으면 유사도가 대칭이 되어, "A가 B를 참조하지만 B는 A를 참조하지 않는" 비대칭 관계를 표현할 수 없다.

## 왜 강력한가

- **경로 길이 $O(1)$** — [[RNN]]은 두 단어 사이 거리만큼 변환을 거쳐야 하지만, 여기선 모든 쌍이 한 번에 직접 연결된다. [[장기 의존성]]이 구조적으로 해결된다.
- **완전 병렬** — 시점 순서에 묶이지 않아 전 위치를 한 번의 [[행렬곱]]으로 계산한다. GPU를 꽉 채워 쓸 수 있고, 이게 대규모 학습의 전제였다.
- **동적 가중치** — [[CNN]]의 커널은 입력과 무관하게 고정이지만, 어텐션 가중치는 **입력에 따라 매번 새로 계산**된다.

대가는 **$O(n^2)$** 다. 길이 $n$인 문장의 $n \times n$ 점수 행렬을 만들기 때문에, 문맥을 2배 늘리면 비용은 4배가 된다. [[LLM]]의 컨텍스트 한도가 비싼 근본 이유.

## 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.d_k = d_model

    def forward(self, x, mask=None):
        Q, K, V = self.q(x), self.k(x), self.v(x)          # 셋 다 같은 x에서
        scores = Q @ K.transpose(-2, -1) / self.d_k ** 0.5  # (B, L, L)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return attn @ V, attn


sa = SelfAttention(64)
x = torch.randn(1, 6, 64)          # 토큰 6개
out, attn = sa(x)
print(out.shape, attn.shape)       # torch.Size([1, 6, 64]) torch.Size([1, 6, 6])
```

`attn`이 $6 \times 6$인 것에 주목 — **모든 토큰 쌍**의 관계 점수다. 여기가 $O(n^2)$이 나오는 자리.

## 마스킹 두 종류

```python
L = 6
# 1) 미래 가리기 — [[Causal Mask]] (GPT)
causal = torch.tril(torch.ones(L, L))            # 하삼각만 1

# 2) 패딩 가리기 — [PAD] 자리를 무시
pad_mask = (input_ids != pad_id).unsqueeze(1)    # (B, 1, L)
```

BERT는 1번을 쓰지 않아 양방향으로 문맥을 보고, GPT는 써서 자기회귀 생성을 한다 — [[GPT와 BERT]]의 갈림길이 바로 이 한 줄이다.

## 순서 정보의 부재

$X$의 행 순서를 섞으면 출력도 똑같이 섞일 뿐, 값 자체는 변하지 않는다(순열 동변). 즉 Self-Attention은 **어순을 전혀 모른다**. 그래서 [[위치 인코딩]]을 입력에 더해줘야 한다.

관련: [[Attention]] · [[Multi-Head Attention]] · [[Cross-Attention]] · [[위치 인코딩]] · [[Causal Mask]] · [[Transformer]]
