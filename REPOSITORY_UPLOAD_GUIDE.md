# GitHub Repository 업로드 가이드

## 1. GitHub에서 새 저장소 만들기

GitHub 오른쪽 위 `+` 버튼을 누른 뒤 `New repository`를 선택합니다.

추천 저장소 이름:

```text
gpt2lite-finance
```

설정은 다음처럼 하면 됩니다.

- Visibility: Public
- README 자동 생성: 체크하지 않아도 됨
- .gitignore 자동 생성: 체크하지 않아도 됨
- License: 필요하면 MIT 선택

이 프로젝트 안에 이미 `README.md`, `.gitignore`, `LICENSE`가 포함되어 있습니다.

---

## 2. 업로드해야 하는 위치

GitHub 저장소의 **최상위 폴더(root)**에 아래 파일과 폴더를 그대로 올리면 됩니다.

```text
README.md
REPOSITORY_UPLOAD_GUIDE.md
requirements.txt
prepare_data.py
train.py
sample.py
data/
gpt2lite/
results/
checkpoints/
LICENSE
.gitignore
```

즉, GitHub에 들어갔을 때 첫 화면에서 `README.md`, `train.py`, `sample.py`, `gpt2lite` 폴더가 바로 보여야 합니다.

---

## 3. Git 명령어로 올리는 방법

터미널에서 이 프로젝트 폴더로 이동한 뒤 아래 명령어를 실행합니다.

```bash
git init
git add .
git commit -m "Implement tiny GPT on finance corpus"

git branch -M main
git remote add origin https://github.com/seokmin142/gpt2lite-finance-repo.git
git push -u origin main
```

이 저장소의 GitHub 주소는 `https://github.com/seokmin142/gpt2lite-finance-repo`입니다.

---

## 4. 웹 브라우저에서 직접 업로드하는 방법

Git 명령어가 어렵다면 GitHub 웹 화면에서도 업로드할 수 있습니다.

1. 새 repository 생성
2. `Add file` 클릭
3. `Upload files` 클릭
4. 이 폴더 안의 파일과 폴더 전체를 드래그 앤 드롭
5. commit message에 아래 문구 입력

```text
Implement tiny GPT on finance corpus
```

6. `Commit changes` 클릭

---

## 5. 제출 전 확인할 것

GitHub 저장소에서 다음 항목이 보여야 합니다.

- README에서 과제 설명이 보이는지
- `gpt2lite/model.py`에 GPT 모델 코드가 있는지
- `data/finance_corpus.txt`가 Tiny Shakespeare가 아닌지
- `results/training_log.csv`가 있는지
- `results/loss_curve.png`가 있는지
- `results/sample_after_training.txt`가 있는지
- `train.py` 실행 명령어가 README에 있는지

이 항목들이 있으면 “구현 + 설명 + 훈련 결과 제시” 형식이 갖춰진 것입니다.
