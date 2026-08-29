---
title: Layer Normalization
tags:
  - NLP
  - 딥러닝
  - 개념
aliases:
  - LayerNorm
  - LN
  - Add & Norm
publish: true
---

[[Transformer]] 블록의 접착제. 하위층마다 붙는 **Add & Norm**의 Norm 부분이다.

각 토큰 벡터를 **자기 자신의 특징 축**에서 정규화한다.

$$\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu = \frac{1}{d}\sum_{i=1}^{d} x_i$$

$\gamma, \beta$는 학습되는 스케일·이동 파라미터다(정규화로 잃은 표현력을 되찾는 장치 — [[배치 정규화]]와 동일).

## BatchNorm과 무엇이 다른가

| | [[배치 정규화\|BatchNorm]] | LayerNorm |
|---|---|---|
| 평균·분산을 재는 축 | **배치** 방향 (같은 채널의 여러 샘플) | **특징** 방향 (한 샘플 안의 전 차원) |
| 배치 크기 의존 | 있음 (작으면 통계가 불안정) | 없음 |
| 학습/추론 동작 | 다름 (이동평균 사용) | 같음 |
| 가변 길이 시퀀스 | 취약 (패딩이 통계를 오염) | 무관 |
| 주 사용처 | [[CNN]] | Transformer, [[RNN]] |

NLP에서 BatchNorm이 곤란한 이유가 분명하다. 문장 길이가 제각각이라 위치 $t$에 실제 토큰이 있는 샘플 수가 매번 달라지고, `[PAD]` 자리가 배치 통계를 오염시킨다. LayerNorm은 **토큰 하나 안에서** 계산하므로 배치·길이와 완전히 무관하다.

또 추론 시 배치 크기 1로 요청이 들어오는 서빙 환경에서도 동작이 학습 때와 똑같다는 게 실무상 큰 장점이다([[FastAPI 서빙]]).

```python
import torch
import torch.nn as nn

x = torch.randn(2, 10, 512)          # (batch, seq, d_model)

ln = nn.LayerNorm(512)               # 마지막 축(512)에 대해 정규화
out = ln(x)

print(out.shape)                      # torch.Size([2, 10, 512])
print(out[0, 0].mean().item(), out[0, 0].std().item())   # ≈ 0, ≈ 1
```

`nn.LayerNorm(512)`의 인자가 **정규화할 축의 크기**라는 점에 주의 — 배치나 길이와는 아무 상관이 없다.

## Add: 잔차 연결

Norm 앞의 Add는 [[Skip Connection]]이다. $x + F(x)$ 형태로 입력을 그대로 더해준다.

- **기울기 고속도로** — 역전파 시 $\frac{\partial}{\partial x}(x + F(x)) = 1 + F'$ 이라 기울기가 최소 1은 흐른다. 96층까지 쌓아도 [[그래디언트 소실]]이 안 생기는 이유([[ResNet]]과 완전히 같은 논리).
- **잔차 스트림** — 각 블록이 표현을 통째로 새로 만드는 게 아니라 **조금씩 덧쓰는** 구조가 된다. 현대 [[LLM]] 해석 연구에서 이 누적 경로를 "residual stream"이라 부르며 중심 개념으로 다룬다.

## 두는 위치가 중요하다

```python
x = norm(x + sublayer(x))     # Post-LN — 원논문. warmup 없으면 학습 불안정
x = x + sublayer(norm(x))     # Pre-LN — 현대 표준. 잔차 경로가 정규화를 안 거침
```

Pre-LN은 입력에서 출력까지 아무 변환 없는 경로가 뚫려 기울기가 그대로 흐른다. 대신 최종 출력에는 정규화가 안 걸리므로 마지막에 `final_norm`을 한 번 더 붙여준다.

## RMSNorm

평균 빼기를 생략하고 크기(RMS)로만 나누는 경량 변형. LLaMA 이후 [[LLM]]의 기본값이다 — 성능은 비슷한데 연산이 더 싸다.

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}}$$

관련: [[Transformer]] · [[배치 정규화]] · [[Skip Connection]] · [[ResNet]] · [[그래디언트 소실]]
