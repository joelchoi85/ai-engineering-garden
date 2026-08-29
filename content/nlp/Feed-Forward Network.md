---
title: Feed-Forward Network
tags:
  - NLP
  - 개념
aliases:
  - FFN
  - Position-wise FFN
  - MLP 블록
publish: true
---

[[Transformer]] 블록의 후반부. 어텐션이 끝난 뒤 **각 토큰을 독립적으로** 통과시키는 작은 2층 [[MLP]]다.

$$\text{FFN}(x) = W_2\,\sigma(W_1 x + b_1) + b_2$$

- $W_1: d_{model} \to d_{ff}$ (넓히기), $W_2: d_{ff} \to d_{model}$ (되돌리기)
- 관례적으로 $d_{ff} = 4 \times d_{model}$ (512 → 2048 → 512)
- 활성화는 원논문 [[ReLU]], 요즘은 GELU/SwiGLU

## 왜 필요한가 — 어텐션만으로는 부족하다

[[Self-Attention]]의 출력은 결국 **Value들의 가중평균**이다. 가중치 계산에는 [[Softmax]]가 끼지만, 값을 섞는 연산 자체는 선형이다. 선형 변환만 쌓으면 아무리 깊어도 하나의 선형 변환과 같다([[비선형성]]).

FFN이 그 사이에 비선형 변환을 끼워 넣는다. 역할 분담을 한 줄로 정리하면:

| 부품 | 방향 | 하는 일 |
|---|---|---|
| [[Multi-Head Attention]] | 토큰 **간** (가로) | 누가 누구를 참조할지 — 문맥 수집 |
| **FFN** | 토큰 **내** (세로) | 수집한 문맥을 가공 — 특징 변환 |

"섞고(mix) → 생각하고(think)"의 반복. 어느 하나만으로는 안 된다.

## Position-wise의 의미

같은 $W_1, W_2$를 **모든 위치에 똑같이** 적용한다. 토큰마다 다른 파라미터를 쓰는 게 아니다.

```python
x.shape          # (B, L, d_model)
nn.Linear(d_model, d_ff)(x)      # 마지막 축에만 작용 → (B, L, d_ff)
```

즉 커널 크기 1인 [[합성곱]]과 수학적으로 같다([[가중치 공유]]). 위치별로 독립이라 병렬화가 완벽하다.

## 파라미터의 3분의 2가 여기 있다

$d_{ff} = 4 d_{model}$이므로 FFN 파라미터는 $8 d_{model}^2$, 어텐션은 $4 d_{model}^2$ ($W_Q,W_K,W_V,W_O$). **[[LLM]] 가중치의 약 2/3가 FFN이다.**

그래서 "Transformer의 지식이 어디 저장돼 있나"를 물으면 FFN이 유력한 답이다. $W_1$의 각 행을 Key, $W_2$의 각 열을 Value로 보면 FFN은 일종의 **key-value 메모리**로 해석된다 — 특정 패턴이 들어오면 관련 정보를 꺼내오는 조회 테이블. 모델 편집·지식 삭제 연구가 FFN을 겨냥하는 이유다.

## 구현

```python
import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


ffn = FeedForward()
x = torch.randn(2, 10, 512)
print(ffn(x).shape)          # torch.Size([2, 10, 512])
```

## SwiGLU — 현대 LLM의 기본형

LLaMA 계열 이후 표준이 된 변형. 게이트를 하나 더 둬서 "얼마나 통과시킬지"를 학습한다([[LSTM]]의 게이트와 같은 발상).

$$\text{SwiGLU}(x) = \big(\text{Swish}(xW_1) \odot xW_3\big)W_2$$

```python
class SwiGLU(nn.Module):
    def __init__(self, d_model=512, d_ff=1376):    # 파라미터 수를 맞추려 d_ff를 2/3로
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))
```

행렬이 3개가 되므로 같은 파라미터 예산을 맞추려고 $d_{ff}$를 $\frac{8}{3}d_{model}$ 정도로 줄여 쓴다.

## MoE로 가는 길

FFN이 파라미터의 대부분이자 연산의 큰 몫이라, 이걸 여러 개(expert) 두고 토큰마다 **일부만 활성화**하는 게 Mixture-of-Experts다. 전체 파라미터는 키우면서 토큰당 연산량은 유지하는 전략.

관련: [[Transformer]] · [[Multi-Head Attention]] · [[MLP]] · [[비선형성]] · [[ReLU]] · [[Layer Normalization]]
