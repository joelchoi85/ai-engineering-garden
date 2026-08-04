---
title: Git
tags:
  - 도구
  - 개념
aliases:
  - 버전 관리
publish: true
---

코드의 **변경 이력을 스냅샷으로 쌓고, 갈라졌다 합칠 수 있게** 해주는 분산 버전 관리 시스템. 협업 도구이기 이전에 "언제든 되돌아갈 수 있다"는 안전망이다.

## 3개의 공간

```
작업 디렉터리  --git add-->  스테이징  --git commit-->  로컬 저장소  --git push-->  원격
```

`add`로 이번 커밋에 담을 변경만 골라 담고, `commit`으로 스냅샷을 굳힌다. 이 중간 단계가 있어서 "한 파일에서 두 가지를 고쳤을 때 하나만 커밋"이 가능하다.

## 매일 쓰는 명령

```bash
git status                     # 지금 상태 (막히면 일단 이것)
git add -p                     # 변경 조각 단위로 골라 담기
git commit -m "feat: 감성분석 API 추가"
git log --oneline --graph      # 이력 보기

git switch -c feature/rag      # 새 브랜치 만들고 이동
git switch main
git merge feature/rag

git pull --rebase              # 원격 변경을 당겨오되 이력을 깔끔하게
git push -u origin feature/rag
```

## 되돌리기

| 상황 | 명령 |
|---|---|
| 아직 add 안 한 변경 취소 | `git restore <파일>` |
| add한 걸 내리기 | `git restore --staged <파일>` |
| 마지막 커밋 메시지 수정 | `git commit --amend` |
| 공유한 커밋 취소 | `git revert <해시>` (되돌리는 새 커밋을 만듦) |
| 잠깐 치워두기 | `git stash` → `git stash pop` |

⚠️ 이미 push한 이력은 `reset --hard`로 갈아엎지 않는다. 남의 이력이 꼬인다. 공유된 것은 `revert`.

## ML 프로젝트에서의 Git

일반 개발과 다른 점이 있다.

- **데이터·가중치는 Git에 넣지 않는다.** 바이너리라 diff가 안 되고 저장소가 순식간에 GB 단위로 부푼다. Git LFS나 별도 스토리지(S3)를 쓰고, 코드에는 경로/버전만 남긴다.
- **노트북(.ipynb)은 diff가 지옥이다.** 출력 셀까지 JSON으로 들어가 충돌이 잦다. 커밋 전 출력 비우기(`nbstripout`)를 습관화하거나, 확정된 로직은 `.py`로 옮긴다.
- **비밀키는 절대 커밋하지 않는다.** `.env`는 `.gitignore`에 넣고, `.env.example`만 공유한다. 한 번 올라간 키는 이력에 영원히 남으니 즉시 폐기·재발급.

```gitignore
# .gitignore 예시
__pycache__/
.venv/
.env
data/
*.pt
*.onnx
.ipynb_checkpoints/
```

관련: [[파이썬 가상환경]] · [[Docker]]
