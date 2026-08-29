---
title: Transformer
tags:
  - NLP
  - 네트워크
  - 모델
publish: true
---

RNN을 걷어내고 [[Self-Attention]]만으로 시퀀스를 처리하는 모델(2017, *Attention is All You Need*). 현대 [[LLM]]의 뼈대.

## 왜 나왔나

[[RNN]] 계열의 근본 한계는 **순차성**이다. $t$번째를 계산하려면 $t-1$이 끝나야 하니 GPU를 놀린다. [[LSTM]]으로 [[장기 의존성]]을 완화해도, 두 단어 사이 거리가 $n$이면 정보가 $n$번의 변환을 거쳐야 한다.

Self-Attention은 이걸 뒤집는다.

| | RNN | Self-Attention |
|---|---|---|
| 시점 간 연결 경로 길이 | $O(n)$ | $O(1)$ — 모든 쌍이 직접 연결 |
| 병렬화 | 불가 (순차) | 전 시점 동시 계산 |
| 레이어당 연산량 | $O(n \cdot d^2)$ | $O(n^2 \cdot d)$ |

거리를 $O(1)$로 만들고 병렬화를 얻은 대신 **길이의 제곱**에 비례하는 비용을 치른다. 문장 길이 $n$이 표현 차원 $d$보다 작을 때(대부분의 경우) 이 거래는 압도적으로 이득이고, 이 병렬성이 곧 모델을 거대하게 키울 수 있는 토대가 됐다.

## 전체 구조

```mermaid
graph TB
    subgraph Encoder["Encoder × N"]
        E1[Multi-Head<br/>Self-Attention] --> E2[Add & Norm]
        E2 --> E3[Feed-Forward] --> E4[Add & Norm]
    end
    subgraph Decoder["Decoder × N"]
        D1[Masked Multi-Head<br/>Self-Attention] --> D2[Add & Norm]
        D2 --> D3[Cross-Attention] --> D4[Add & Norm]
        D4 --> D5[Feed-Forward] --> D6[Add & Norm]
    end
    IN[입력 임베딩 + 위치 인코딩] --> E1
    OUT[출력 임베딩 + 위치 인코딩] --> D1
    E4 -.->|Key, Value| D3
    D6 --> L[Linear + Softmax] --> P[다음 토큰 확률]
```

[[Seq2Seq]]의 Encoder-Decoder 골격을 그대로 물려받되, RNN 자리에 어텐션을 끼워 넣은 것이다. Encoder의 출력이 [[Context Vector]] **하나**가 아니라 **토큰 수만큼의 벡터 전부**라는 점이 결정적 차이다 — 병목이 사라진다.

## 블록 하나 해부

Encoder 블록은 두 개의 하위층으로 이루어진다.

$$
\begin{aligned}
h &= \text{LayerNorm}(x + \text{MultiHeadAttn}(x)) \\
y &= \text{LayerNorm}(h + \text{FFN}(h))
\end{aligned}
$$

- **[[Multi-Head Attention]]** — 토큰들이 서로를 참조해 문맥을 섞는다. *토큰 간* 정보 교환.
- **[[Feed-Forward Network|FFN]]** — 각 토큰을 독립적으로 변환한다. *토큰 내* 정보 가공.
- **Add** — [[Skip Connection]]. 층을 깊이 쌓아도 [[그래디언트 소실]]이 안 생기게 하는 핵심.
- **Norm** — [[Layer Normalization]]. 배치가 아니라 특징 축으로 정규화한다.

"섞고 → 가공하고"를 $N$번(원논문 6번, GPT-3는 96번) 반복하는 게 전부다. Attention만으로는 값의 가중평균(선형 연산)에 불과해서, 비선형 변환을 담당하는 FFN이 반드시 짝을 이룬다.

## Decoder의 두 가지 추가

1. **[[Causal Mask|Masked]] Self-Attention** — 미래 토큰을 $-\infty$로 가려 컨닝을 막는다.
2. **[[Cross-Attention]]** — Query는 Decoder에서, Key·Value는 Encoder 출력에서 가져온다. "지금 생성하려는 단어가 입력의 어디를 봐야 하는가"를 담당하는, 번역 모델의 핵심 연결부.

## Pre-LN vs Post-LN

원논문은 잔차를 더한 **뒤** 정규화한다(Post-LN). 그런데 이 방식은 층이 깊어지면 학습이 불안정해서 warmup [[학습률 스케줄링]]이 필수였다. 요즘 모델은 대부분 하위층 **앞**에서 정규화한다(Pre-LN).

```python
# Post-LN (원논문)
x = norm1(x + attn(x))
x = norm2(x + ffn(x))

# Pre-LN (현대 표준) — 잔차 경로가 깨끗하게 뚫려 안정적
x = x + attn(norm1(x))
x = x + ffn(norm2(x))
```

Pre-LN은 입력에서 출력까지 아무 변환도 거치지 않는 잔차 고속도로가 생겨 기울기가 그대로 흐른다([[ResNet]]에서 배운 것과 같은 논리).

## PyTorch로 블록 만들기

```python
import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads,
                                          dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        h = self.norm1(x)                                  # Pre-LN
        attn_out, _ = self.attn(h, h, h, attn_mask=mask)   # Q=K=V → self-attention
        x = x + self.drop(attn_out)                        # 잔차

        x = x + self.drop(self.ffn(self.norm2(x)))         # 잔차
        return x


block = TransformerBlock()
x = torch.randn(2, 10, 512)          # (batch, seq_len, d_model)
print(block(x).shape)                # torch.Size([2, 10, 512])
```

입력과 출력의 shape가 같다 — 그래서 그냥 쌓을 수 있다.

## 통째로 쓰기

바닥부터 짤 일은 드물다. PyTorch 기본 제공:

```python
layer = nn.TransformerEncoderLayer(
    d_model=512, nhead=8, dim_feedforward=2048,
    dropout=0.1, activation="gelu",
    norm_first=True,          # Pre-LN
    batch_first=True,
)
encoder = nn.TransformerEncoder(layer, num_layers=6)

x = torch.randn(2, 10, 512)
print(encoder(x).shape)       # torch.Size([2, 10, 512])
```

패딩 자리를 무시하려면 `src_key_padding_mask`, 미래를 가리려면 `nn.Transformer.generate_square_subsequent_mask(n)`를 넘긴다([[Causal Mask]]).

## 세 갈래 변형

같은 블록을 어떻게 조립하느냐로 계열이 갈린다([[GPT와 BERT]]).

| 구성 | 대표 | 특징 |
|---|---|---|
| Encoder-only | BERT | 양방향. 분류·검색 |
| Decoder-only | GPT, Claude | [[Causal Mask]]. 생성. 현재 [[LLM]]의 주류 |
| Encoder-Decoder | T5, 원논문 | 입력↔출력이 다른 과제(번역·요약) |

## 하이퍼파라미터 감각

$d_{model}$(표현 차원), $N$(층 수), $h$(헤드 수), $d_{ff}$(FFN 폭). 관례는 $d_{ff} = 4 d_{model}$, $d_{head} = d_{model}/h = 64$.

| 모델 | $d_{model}$ | $N$ | $h$ |
|---|---|---|---|
| 원논문 Base | 512 | 6 | 8 |
| BERT-base | 768 | 12 | 12 |
| GPT-3 | 12288 | 96 | 96 |

$d_{model}$과 $N$을 함께 키우는 게 성능에 유리하다는 게 Scaling Law의 요지([[LLM]]).

## 약점

- **$O(n^2)$ 메모리·연산** — 긴 문맥이 비싼 근본 원인. FlashAttention(연산 순서 최적화), 희소 어텐션, 상태공간 모델 등이 이 지점을 공격한다.
- **위치를 모른다** — [[위치 인코딩]]을 별도로 더해야 한다.
- **데이터를 많이 먹는다** — RNN/CNN 같은 구조적 편향(inductive bias)이 약해서, 규칙을 데이터로 배워야 한다. 작은 데이터셋에선 오히려 불리하다.

관련: [[Self-Attention]] · [[Multi-Head Attention]] · [[Feed-Forward Network]] · [[Layer Normalization]] · [[Cross-Attention]] · [[위치 인코딩]] · [[Causal Mask]] · [[GPT와 BERT]] · [[LLM]]
