---
title: TF-IDF
tags:
  - NLP
  - 개념
aliases:
  - Bag of Words
  - BoW
publish: true
---

딥러닝 이전 시대의 텍스트 수치화 방법. 지금도 검색·[[RAG]]의 키워드 검색기로 현역이다.

## Bag of Words

문서를 **단어 등장 횟수 벡터**로 표현한다. 순서를 버리고("가방에 단어를 쏟아넣듯") 빈도만 남긴다.

- 장점: 단순하고 빠르다.
- 단점: 어순이 사라지고("개가 사람을 물다" = "사람이 개를 물다"), `그리고`·`이다` 같은 흔한 단어가 점수를 독점한다.

## TF-IDF

$$\text{TF-IDF}(t, d) = \underbrace{\text{TF}(t,d)}_{\text{문서 }d\text{ 안 빈도}} \times \underbrace{\log \frac{N}{\text{DF}(t)}}_{\text{희소성 보너스}}$$

- **TF** — 이 문서에 많이 나오면 중요하다.
- **IDF** — 다른 문서에도 죄다 나오면 안 중요하다(`이다`, `그리고`).

곱하면 "**이 문서에는 자주 나오지만 다른 문서엔 드문 단어**"가 높은 점수를 받는다. 문서를 특징짓는 단어를 골라내는 셈.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

docs = ["고양이는 귀엽다", "강아지는 귀엽다", "고양이는 생선을 좋아한다"]

vec = TfidfVectorizer()
X = vec.fit_transform(docs)          # (문서 수, 어휘 수) 희소 행렬

print(vec.get_feature_names_out())   # ['강아지는' '고양이는' '귀엽다' '생선을' '좋아한다']
print(X.toarray().round(2))
# '귀엽다'는 2개 문서에 등장 → IDF가 낮아 점수도 낮다
```

문서 간 유사도는 코사인으로 잰다:

```python
from sklearn.metrics.pairwise import cosine_similarity
print(cosine_similarity(X[0], X[1]))   # 고양이 문서 vs 강아지 문서
```

## 한계, 그리고 다음 단계

TF-IDF는 **글자가 겹쳐야만** 비슷하다고 판단한다. "자동차"와 "승용차"는 완전히 남남이다. 이 의미의 벽을 넘으려고 [[Word2Vec]] → [[임베딩]] → 문장 임베딩([[벡터 데이터베이스]])으로 발전했다.

그래도 정확한 고유명사·코드·품번 검색은 여전히 TF-IDF 계열(BM25)이 강해서, 실전 [[RAG]]에선 **키워드 검색 + 벡터 검색을 섞는 하이브리드**를 쓴다.

관련: [[토큰화]] · [[Word2Vec]] · [[RAG]] · [[벡터]]
