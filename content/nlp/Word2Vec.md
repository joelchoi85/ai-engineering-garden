---
title: Word2Vec
tags:
  - NLP
  - 모델
  - 개념
publish: true
---

"**단어의 의미는 함께 등장하는 이웃이 결정한다**"(분포 가설)를 신경망으로 구현한 것. [[TF-IDF]]가 못 넘던 의미의 벽을 넘어 [[임베딩]] 시대를 연 모델.

## 두 가지 학습 방식

- **CBOW** — 주변 단어들로 가운데 단어를 맞힌다. (`오늘 __ 정말 맑다` → `날씨`)
- **Skip-gram** — 반대로 가운데 단어로 주변을 맞힌다. 느리지만 드문 단어에 강해 더 많이 쓰인다.

정답을 맞히려고 학습하다 보면 **가중치 행렬 자체가 단어 벡터**가 된다. 예측은 핑계고 부산물인 벡터가 목적인 셈.

## 유명한 성질

$$\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}$$

의미 관계가 벡터의 방향과 거리로 나타난다. 유사도는 코사인으로 잰다.

```python
from gensim.models import Word2Vec

corpus = [["고양이", "생선", "좋아한다"],
          ["강아지", "산책", "좋아한다"]]          # 토큰화된 문장 리스트

model = Word2Vec(corpus, vector_size=100, window=5,
                 min_count=1, sg=1)               # sg=1 → Skip-gram

print(model.wv["고양이"].shape)                    # (100,)
print(model.wv.most_similar("고양이", topn=3))
```

PyTorch에선 이 결과를 [[임베딩]] 층의 초기값으로 넣어 쓸 수 있다:

```python
import torch, torch.nn as nn

weights = torch.tensor(model.wv.vectors)
emb = nn.Embedding.from_pretrained(weights, freeze=False)  # 이어서 미세조정
```

## 한계

**단어 하나에 벡터 하나**뿐이라 문맥을 못 담는다. "배가 아프다 / 배를 타다 / 배가 달다"의 `배`가 전부 같은 벡터다. 이 문제는 문맥에 따라 벡터가 달라지는 [[Transformer]] 기반 모델([[GPT와 BERT]])이 해결한다.

관련: [[임베딩]] · [[토큰화]] · [[TF-IDF]] · [[벡터]]
