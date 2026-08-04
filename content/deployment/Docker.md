---
title: Docker
tags:
  - 배포
  - 도구
  - 개념
aliases:
  - 컨테이너
  - Dockerfile
publish: true
---

애플리케이션과 **실행에 필요한 환경 전체**를 하나의 이미지로 묶어, 어디서 실행해도 같게 동작시키는 도구. "제 컴퓨터에선 되는데요"를 없앤다.

ML에서 특히 중요한 이유: 파이썬 버전, CUDA/cuDNN 버전, 라이브러리 버전이 조금만 어긋나도 모델이 안 돌거나 결과가 달라진다. [[파이썬 가상환경]]이 파이썬 패키지까지만 격리한다면, Docker는 **OS 레벨 라이브러리까지** 격리한다.

## 3개 개념

- **Dockerfile** — 환경을 만드는 레시피(코드)
- **이미지** — 레시피를 빌드한 결과물(스냅샷)
- **컨테이너** — 이미지를 실행한 프로세스

이미지는 **읽기 전용 레이어의 스택**이고, 각 명령이 한 레이어가 된다. 이 구조가 캐시 전략을 좌우한다.

## ML 서빙용 Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# 1) 의존성 먼저 — 코드만 바뀌면 이 레이어는 캐시가 재사용된다
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) 코드와 가중치는 나중에
COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**순서가 핵심이다.** `COPY . .`를 먼저 하면 코드 한 줄 고칠 때마다 무거운 `pip install`이 전부 다시 돈다.

```bash
docker build -t review-api:0.1 .
docker run --rm -p 8000:8000 review-api:0.1
docker run --rm --gpus all -p 8000:8000 review-api:0.1     # GPU 사용 시
```

`-p 8000:8000` = 호스트 8000 → 컨테이너 8000. `--host 0.0.0.0`으로 띄우지 않으면 컨테이너 밖에서 접속이 안 된다(흔한 함정).

## ML 특화 팁

- **베이스 이미지** — GPU가 필요하면 `pytorch/pytorch:...-cuda...` 또는 `nvidia/cuda:...`. `python:slim`에 직접 CUDA를 깔지 말 것.
- **모델 가중치를 이미지에 넣을까?** 수 GB면 이미지가 비대해진다. 볼륨 마운트(`-v`)나 시작 시 오브젝트 스토리지에서 내려받는 편이 낫다.
- **`.dockerignore`** — `.git`, `data/`, `__pycache__`, 노트북 체크포인트를 제외. 빌드 컨텍스트가 수 GB면 빌드가 느려진다.
- **버전 고정** — `requirements.txt`에 `==`로 정확히 고정해야 재현성이 생긴다. Docker를 쓰는 이유의 절반이 이것.
- **태그에 `latest`를 쓰지 말 것** — 롤백이 불가능해진다.

## docker compose

API + 벡터 DB처럼 여러 컨테이너가 필요할 때.

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      - MODEL_PATH=/models/model.pt
    volumes:
      - ./models:/models
    depends_on: [vectordb]
  vectordb:
    image: qdrant/qdrant:latest
    ports: ["6333:6333"]
```

관련: [[FastAPI 서빙]] · [[파이썬 가상환경]] · [[Git]] · [[벡터 데이터베이스]]
