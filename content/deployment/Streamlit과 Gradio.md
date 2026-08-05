---
title: Streamlit과 Gradio
tags:
  - 배포
  - 도구
  - 개념
aliases:
  - Streamlit
  - Gradio
  - 프로토타입
publish: true
---

프런트엔드 지식 없이 **파이썬만으로 데모 웹앱**을 만드는 도구. 모델을 남에게 보여주고 피드백받는 가장 빠른 길이다.

| | Gradio | Streamlit |
|---|---|---|
| 지향 | 모델 입출력 데모 | 데이터 대시보드·앱 |
| 강점 | 몇 줄로 완성, HF Spaces 무료 배포 | 위젯·레이아웃 자유도 |
| 쓸 때 | "이 모델 써보세요" | "이 데이터 살펴보세요" |

## Gradio

```python
import gradio as gr

def classify(text):
    probs = predict(text)                      # {"긍정": 0.92, "부정": 0.08}
    return probs

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(label="리뷰", lines=3),
    outputs=gr.Label(num_top_classes=3),
    examples=["배송이 빨라요", "화면에 흠집이 있네요"],
    title="리뷰 감성 분석",
)

demo.launch()                                  # share=True → 임시 공개 URL
```

`gr.Interface(fn, inputs, outputs)` 세 개면 끝난다. `examples`를 넣어두면 남이 바로 눌러볼 수 있어 데모 완성도가 확 오른다.

## Streamlit

```python
import streamlit as st

@st.cache_resource                              # 모델은 한 번만 로드!
def load_model():
    m = MyModel()
    m.load_state_dict(torch.load("model.pt"))
    m.eval()
    
    return m

model = load_model()

st.title("리뷰 감성 분석")
text = st.text_area("리뷰를 입력하세요")

if st.button("분석"):
    with st.spinner("추론 중..."):
        result = predict(model, text)
    st.bar_chart(result)
    st.json(result)
```

⚠️ **Streamlit은 위젯을 건드릴 때마다 스크립트 전체를 위에서부터 다시 실행한다.** 그래서 모델 로드는 반드시 `@st.cache_resource`(객체용) 또는 `@st.cache_data`(데이터용)로 감싼다. 안 그러면 버튼 한 번에 모델을 다시 로드한다.

## 프로토타입과 제품의 경계

이 도구들은 **데모**용이다. 동시 접속·인증·버전 관리·모니터링이 필요해지는 순간 [[FastAPI 서빙]]으로 API를 분리하고, UI는 API를 호출만 하게 바꾼다.

```python
import requests
res = requests.post("http://api:8000/predict", json={"text": text}, timeout=10).json()
```

이렇게 분리해두면 UI와 모델을 따로 배포·확장할 수 있다.

관련: [[FastAPI 서빙]] · [[Docker]] · [[모델 저장과 로드]]
