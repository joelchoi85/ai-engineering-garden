---
title: FastAPI 서빙
tags:
  - 배포
  - 도구
  - 개념
aliases:
  - FastAPI
  - 모델 서빙
publish: true
---

학습한 모델을 **HTTP API로 감싸** 다른 서비스가 쓸 수 있게 만드는 것. 노트북 안의 모델과 제품의 경계선이다.

FastAPI를 쓰는 이유: 파이썬 타입 힌트만으로 요청/응답 검증(Pydantic)과 문서(`/docs`)가 자동 생성되고, 비동기 처리가 기본이다.

## 최소 서버

```python
# main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
import torch

state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model = MyModel()
    model.load_state_dict(torch.load("model.pt", map_location="cpu"))
    model.eval()                      # [[model.eval과 no_grad]]
    state["model"] = model            # 서버 시작 시 1회만 로드
    yield
    state.clear()

app = FastAPI(lifespan=lifespan)

class Req(BaseModel):
    text: str

class Res(BaseModel):
    label: str
    score: float

@app.post("/predict", response_model=Res)
def predict(req: Req):
    with torch.no_grad():
        logits = state["model"](encode(req.text))
        prob = torch.softmax(logits, dim=-1)[0]
    i = int(prob.argmax())
    return Res(label=LABELS[i], score=float(prob[i]))

@app.get("/health")
def health():
    return {"status": "ok"}
```

실행: `uvicorn main:app --host 0.0.0.0 --port 8000` → `http://localhost:8000/docs`에서 바로 테스트할 수 있다.

## 서빙에서 중요한 것들

- **모델은 시작할 때 딱 한 번 로드한다.** 요청마다 `torch.load`를 하면 지연이 수백 배가 된다. 가장 흔한 실수.
- **`torch.no_grad()` + `eval()`** — 안 하면 메모리가 계속 쌓이고 결과도 흔들린다.
- **`/health` 엔드포인트** — 컨테이너 오케스트레이터가 살아있는지 확인하는 통로([[Docker]]).
- **워커 수 조심** — `uvicorn --workers 4`는 프로세스 4개 = 모델 4벌이 메모리에 올라간다. GPU라면 보통 워커 1개 + 내부 배치가 낫다.
- **CPU 추론이면 스레드 제한** — `torch.set_num_threads(1)`로 워커 간 경합을 막는다.

## 동기 vs 비동기

모델 추론은 CPU/GPU를 점유하는 **블로킹** 작업이다. `async def` 안에서 그냥 호출하면 이벤트 루프가 멈춰 동시 요청이 전부 밀린다.

```python
from fastapi.concurrency import run_in_threadpool

@app.post("/predict")
async def predict(req: Req):
    return await run_in_threadpool(infer, req.text)   # 스레드풀로 넘긴다
```

간단히는 `def`(동기)로 선언하면 FastAPI가 알아서 스레드풀에서 실행해준다.

## 다음 단계

지연이 문제면 [[모델 변환]]·[[양자화]]로 모델 자체를 줄이고, 처리량이 문제면 요청을 모아 한 번에 처리하는 **동적 배칭**을 붙인다. 그리고 어디서나 같은 환경으로 돌리려면 [[Docker]]로 감싼다.

관련: [[모델 저장과 로드]] · [[Docker]] · [[Streamlit과 Gradio]] · [[모델 변환]]
