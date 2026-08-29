---
title: Attention
tags:
  - NLP
  - 개념
aliases:
  - 어텐션
publish: true
---

[[Seq2Seq]]의 [[Context Vector]] 병목을 푸는 메커니즘. 한 줄: **"Decoder가 단어를 만들 때마다 입력 전체를 다시 보되, 지금 필요한 곳에 더 큰 가중치를 둬서 본다."**

메모 하나가 아니라 매 출력 시점마다 새로 계산한 "맞춤 요약"을 본다. "étudiant(학생)"를 만들 땐 입력의 "student"에 집중한 요약, 다른 단어를 만들 땐 또 다른 곳에 집중. 입력 정보가 벡터 하나에 갇히지 않아 긴 문장에 강하다.

## 3단계로 보는 계산

어떤 어텐션이든 골격은 같다([[Query Key Value]]).

1. **점수** — 지금의 Query와 각 위치의 Key가 얼마나 맞는가 → $e_i = \text{score}(q, k_i)$
2. **가중치** — [[Softmax]]로 합이 1이 되게 정규화 → $\alpha_i = \frac{\exp(e_i)}{\sum_j \exp(e_j)}$
3. **가중합** — Value들을 그 비율로 섞는다 → $c = \sum_i \alpha_i v_i$

"질문 던지기 → 관련도 점수 매기기 → 점수대로 내용 섞기". 딱 검색 한 판이다.

## 점수 함수의 두 계보

| | Additive (Bahdanau, 2014) | Dot-Product (Luong, 2015) |
|---|---|---|
| 식 | $v^T \tanh(W_q q + W_k k)$ | $q^T k$ (또는 $q^T W k$) |
| 특징 | 작은 [[MLP]]로 학습. $q,k$ 차원이 달라도 됨 | 파라미터 없음. **행렬곱 한 번**이라 훨씬 빠름 |
| 지금 | 거의 안 씀 | [[Transformer]]가 채택 (Scaled Dot-Product) |

[[Transformer]]가 내적을 고른 이유는 단순하다 — GPU에서 [[행렬곱]] 한 번으로 전 위치를 동시에 처리할 수 있어서. 다만 차원 $d_k$가 커지면 내적 값의 분산이 함께 커져 [[Softmax]]가 한쪽으로 쏠리고 기울기가 죽는다. 그래서 $\sqrt{d_k}$로 나눈다.

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

## 구현

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, mask=None):
    """q: (B, Lq, d)   k, v: (B, Lk, d)"""
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / d_k ** 0.5        # (B, Lq, Lk)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)                   # 행마다 합 = 1
    return weights @ v, weights                           # (B, Lq, d), (B, Lq, Lk)


q = torch.randn(1, 3, 8)      # Query 3개
k = v = torch.randn(1, 5, 8)  # 입력 위치 5개
out, w = scaled_dot_product_attention(q, k, v)
print(out.shape, w.shape)     # torch.Size([1, 3, 8]) torch.Size([1, 3, 5])
print(w.sum(-1))              # 각 행의 합이 1
```

`mask`에 0인 자리를 $-\infty$로 채우는 이유는 $e^{-\infty} = 0$이라 [[Softmax]] 후 가중치가 정확히 0이 되기 때문이다. 패딩 무시와 [[Causal Mask]] 둘 다 이 한 줄로 처리된다.

PyTorch 2.0부터는 최적화된 구현이 내장돼 있다:

```python
out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
```

## 부수입: 해석 가능성

가중치 행렬 $\alpha$를 히트맵으로 그리면 "출력의 이 단어가 입력의 어디를 봤는지"가 보인다. 번역 모델에서 어순이 뒤집히는 언어쌍의 정렬이 대각선에서 꺾이는 그림이 유명하다([[Grad-CAM]]이 CNN에 해준 역할과 비슷).

⚠️ 다만 어텐션 가중치가 곧 모델의 근거라고 단정하긴 어렵다는 반론도 많다 — 참고 지표로 보는 게 안전하다.

## 다음 단계

Q·K·V를 **서로 다른 두 시퀀스**에서 뽑으면 [[Cross-Attention]], **같은 문장**에서 뽑으면 [[Self-Attention]]이다. 후자를 여러 관점으로 병렬화한 게 [[Multi-Head Attention]]이고, 그걸 쌓으면 [[Transformer]]다.

관련: [[Query Key Value]] · [[Self-Attention]] · [[Cross-Attention]] · [[Seq2Seq]] · [[Softmax]]
