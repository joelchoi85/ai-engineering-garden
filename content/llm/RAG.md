---
title: RAG
tags:
  - LLM
  - 개념
aliases:
  - Retrieval-Augmented Generation
  - 검색 증강 생성
publish: true
---

**검색(Retrieval) + 생성(Generation)** — 질문과 관련된 문서를 먼저 찾아 프롬프트에 넣고, [[LLM]]이 그 근거만 보고 답하게 하는 구조. [[할루시네이션]]·지식 컷오프·컨텍스트 한도를 한 번에 완화하는 실전 표준.

> 비유: 시험을 암기로 치르는 대신(파인튜닝) **오픈북**으로 치르게 하는 것.

## 파이프라인

```mermaid
graph LR
    A[문서] --> B[청킹]
    B --> C[임베딩]
    C --> D[(벡터 DB)]
    E[질문] --> F[임베딩]
    F --> G[유사도 검색]
    D --> G
    G --> H[상위 k개 청크]
    H --> I[프롬프트 조립]
    E --> I
    I --> J[LLM 생성]
```

**색인 단계(오프라인)**: 문서 → 청킹 → [[임베딩]] → [[벡터 데이터베이스]] 저장
**질의 단계(온라인)**: 질문 임베딩 → 유사도 검색 → 상위 k개 + 질문으로 프롬프트 조립 → 생성

## 청킹 (Chunking)

문서를 통째로 넣을 수 없으니 조각으로 자른다. 여기가 RAG 품질의 첫 번째 갈림길이다.

- 너무 크면 → 관련 없는 내용이 섞여 검색 정밀도가 떨어지고 토큰을 낭비
- 너무 작으면 → 문맥이 잘려 "그것은"이 무엇인지 알 수 없게 됨
- 실무 기본값: **500~1000자, 10~20% 겹침(overlap)**
- 문단·헤딩 경계를 지키며 자르면 훨씬 낫다

## 최소 구현

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("jhgan/ko-sroberta-multitask")   # 한국어 문장 임베딩

# 1) 색인
chunks = split_documents(docs, size=800, overlap=100)
vectors = encoder.encode(chunks, normalize_embeddings=True)    # (N, 768)

# 2) 검색 — 정규화했으므로 내적 = 코사인 유사도
def retrieve(question, k=4):
    q = encoder.encode([question], normalize_embeddings=True)  # (1, 768)
    scores = vectors @ q.T                                     # (N, 1)
    idx = np.argsort(-scores.ravel())[:k]
    return [chunks[i] for i in idx]

# 3) 생성
context = "\n\n---\n\n".join(f"[문서 {i+1}]\n{c}" for i, c in enumerate(retrieve(question)))
prompt = f"""아래 문서에만 근거해 답하라. 근거가 없으면 "찾을 수 없습니다"라고 답하라.
각 문장 끝에 [문서 N] 형식으로 출처를 표기하라.

{context}

질문: {question}"""
```

문서가 수만 개를 넘어가면 이 `vectors @ q.T` 전수 비교를 [[벡터 데이터베이스]]의 근사 검색(ANN)으로 바꾼다.

## 품질을 올리는 수순

1. **하이브리드 검색** — 벡터 검색 + [[TF-IDF]] 계열 키워드 검색(BM25) 결합. 고유명사·품번에 강해진다.
2. **Reranker** — 1차로 20개를 넉넉히 뽑고, 교차 인코더로 정밀 재정렬해 상위 4개만 넣는다.
3. **질의 재작성** — 대화 맥락을 반영해 "그거 얼마야?"를 "제품 A의 가격은?"으로 펴서 검색.
4. **메타데이터 필터** — 날짜·부서·문서종류로 후보를 먼저 좁힌다.

## 평가

"답이 그럴듯하다"로는 부족하다. 두 축을 나눠 본다.

- **검색 품질** — 정답 문서가 상위 k에 들어왔는가 (Recall@k, MRR)
- **생성 품질** — 답이 근거 문서에 실제로 있는 내용인가 (Faithfulness / Groundedness)

성능이 나쁠 때 **어느 쪽이 원인인지** 분리해서 봐야 고칠 수 있다. 대부분은 생성이 아니라 검색이 문제다.

관련: [[LLM]] · [[벡터 데이터베이스]] · [[임베딩]] · [[할루시네이션]] · [[파인튜닝]] · [[프롬프트 엔지니어링]]
