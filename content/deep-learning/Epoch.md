---
title: Epoch
tags:
  - 딥러닝
  - 하이퍼파라미터
  - 개념
aliases:
  - 에폭
  - 조기 종료
  - Early Stopping
publish: true
---

**전체 학습 데이터를 처음부터 끝까지 한 번 훑는 것**이 1 epoch. 몇 번 반복할지가 [[하이퍼파라미터]]다.

- 데이터 10,000개, [[배치 사이즈]] 32 → 1 epoch = 313 iteration(가중치 업데이트 313번)
- 10 epoch = 같은 데이터를 10번 다시 봄 = 3,130번 업데이트

한 번만 보고 배우기엔 부족해서 반복하는데, 너무 많이 반복하면 **데이터를 외워버린다**.

| 너무 적으면 | 너무 많으면 |
|---|---|
| 과소적합 — 학습·검증 손실 둘 다 높음 | [[과적합]] — 학습 손실만 계속 하락, 검증 손실은 상승 반전 |

## 조기 종료 (Early Stopping)

그래서 epoch 수를 정확히 맞추려 애쓰기보다, **넉넉히 잡고 검증 손실이 나빠지기 시작하면 멈춘다.** 검증 성능이 개선되지 않은 epoch가 `patience`번 연속되면 종료하고, 가장 좋았던 시점의 가중치를 되돌려 쓴다. [[과적합 방지]] 기법 중 가장 싸고 확실한 축에 든다.

```python
best_loss, patience, wait = float("inf"), 5, 0

for epoch in range(100):                       # 넉넉히
    model.train()
    for x, y in train_loader:                  # DataLoader가 배치를 흘려준다
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()                               # 평가 모드로 전환
    with torch.no_grad():
        val_loss = sum(criterion(model(x), y).item()
                       for x, y in val_loader) / len(val_loader)
    scheduler.step()                           # 학습률 스케줄러는 epoch 단위

    if val_loss < best_loss:
        best_loss, wait = val_loss, 0
        torch.save(model.state_dict(), "best.pt")   # 최고 시점 저장
    else:
        wait += 1
        if wait >= patience:
            print(f"early stop at epoch {epoch}")
            break

model.load_state_dict(torch.load("best.pt"))   # 최고 시점으로 복원
```

- `model.train()` / `model.eval()` 전환을 빼먹으면 [[Dropout]]과 [[배치 정규화]]가 평가 때도 학습 모드로 동작한다([[model.eval과 no_grad]]).
- 검증 손실은 반드시 **검증셋**으로 잰다 — 테스트셋을 여기 쓰면 그때부터 테스트셋은 신뢰할 수 없다([[데이터 분할]]).

관련: [[하이퍼파라미터 튜닝]] · [[미니배치 경사하강법]] · [[학습률 스케줄링]]
