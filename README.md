# GPT 2.0 구현 프로젝트: Finance Corpus로 학습한 Tiny GPT

이 저장소는 수업 과제용으로 만든 **작은 GPT-style decoder-only Transformer 구현 프로젝트**입니다.  
핵심 조건은 **Tiny Shakespeare가 아닌 다른 데이터셋**으로 모델을 학습하고, 학습 결과를 GitHub README와 결과 파일로 제시하는 것입니다.

여기서는 `data/finance_corpus.txt`라는 금융공학/인공지능 주제의 텍스트 코퍼스를 사용했습니다.  
목표는 OpenAI의 실제 GPT-2 크기를 복제하는 것이 아니라, GPT-2 계열 모델의 핵심 구조인 **masked self-attention 기반 decoder-only Transformer**를 PyTorch로 직접 구현하고 학습 실험을 재현 가능하게 정리하는 것입니다.

---

## 1. 과제 해석

과제 문장인 “GPT 2.0을 구현하고 그 내용을 설명한 GitHub repository를 만들어라”는 다음 작업을 의미합니다.

1. GPT 구조를 직접 구현한다.
2. Tiny Shakespeare가 아닌 별도 텍스트 데이터셋을 준비한다.
3. 데이터셋을 `context → next token` 구조로 바꾼다.
4. PyTorch로 모델을 학습한다.
5. 학습 전후 결과를 제시한다.
6. 전체 코드, 실행 방법, 모델 설명, 결과를 GitHub repository에 정리한다.

이 저장소는 위 요구사항을 만족하도록 구성되어 있습니다.

---

## 2. 사용한 데이터셋

- 파일: `data/finance_corpus.txt`
- 주제: financial engineering, risk, portfolio, option hedge, GPT, self-attention
- Tiny Shakespeare 사용 여부: 사용하지 않음
- 토큰화 방식: character-level tokenizer

character-level tokenizer를 사용한 이유는 구현이 단순하고, GPT-style 구조의 핵심인 `next-token prediction`과 `causal mask`를 명확히 보여줄 수 있기 때문입니다.

---

## 3. 모델 구조

구현한 모델은 다음 구성요소를 포함합니다.

- Token Embedding
- Positional Embedding
- Masked Multi-Head Self-Attention
- Feed-Forward Network
- Residual Connection
- Layer Normalization
- Linear Language Modeling Head
- Autoregressive Text Generation

모델은 현재 위치의 token이 미래 token을 볼 수 없도록 lower-triangular causal mask를 사용합니다.  
이 때문에 모델은 문장을 왼쪽에서 오른쪽으로 생성합니다.

---

## 4. 저장소 구조

```text
gpt2lite-finance-repo/
├── README.md
├── REPOSITORY_UPLOAD_GUIDE.md
├── requirements.txt
├── prepare_data.py
├── train.py
├── sample.py
├── data/
│   └── finance_corpus.txt
├── gpt2lite/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   └── tokenizer.py
├── results/
│   ├── RESULTS.md
│   ├── config.json
│   ├── loss_curve.png
│   ├── run_summary.json
│   ├── sample_after_training.txt
│   ├── tokenizer.json
│   └── training_log.csv
└── checkpoints/
    └── tinygpt_finance.pt
```

---

## 5. 설치 방법

```bash
git clone https://github.com/seokmin142/gpt2lite-finance-repo.git
cd gpt2lite-finance-repo

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 6. 데이터 준비

기본 데이터셋은 이미 `data/finance_corpus.txt`에 포함되어 있습니다.  
다시 생성하려면 아래 명령어를 실행합니다.

```bash
python prepare_data.py
```

---

## 7. 학습 실행

아래 명령어는 CPU에서도 비교적 빠르게 실행되는 기본 설정입니다.

```bash
python train.py \
  --data_path data/finance_corpus.txt \
  --max_iters 1200 \
  --eval_interval 300 \
  --n_embd 32 \
  --n_layer 1 \
  --n_head 4 \
  --block_size 32 \
  --batch_size 64 \
  --learning_rate 1e-3
```

학습이 끝나면 다음 파일이 생성됩니다.

- `results/training_log.csv`
- `results/loss_curve.png`
- `results/sample_after_training.txt`
- `results/run_summary.json`
- `checkpoints/tinygpt_finance.pt`

---

## 8. 학습 결과

이번 실행의 결과는 다음과 같습니다.

| 항목 | 값 |
|---|---:|
| 데이터셋 문자 수 | 260,499 |
| Vocabulary size | 28 |
| Device | cpu |
| Final train loss | 0.6301 |
| Final validation loss | 0.3311 |

학습 로그 일부:

```text
step,train_loss,val_loss
1,3.332920551300049,3.2944970926350767
300,1.6000571250915527,1.4779792740948485
600,0.9601762890815735,0.6458140699841557
900,0.7065399885177612,0.42363744899307315
1200,0.6301250457763672,0.33111709949448226
```

학습 곡선은 `results/loss_curve.png`에 저장되어 있습니다.

---

## 9. 생성 결과 예시

학습된 모델에 `in finance,`라는 프롬프트를 넣어 생성한 결과입니다.

```text
in finance and artificial inteligence corrpus prepared for a github repository.
the result section reports training loss validation loss a losss curve a checture neports training masked self attention and feed forward layers.
training reduces cros entropy los.
the down the model assigns hedguage modeling in pytorch.
financial engineering more stable.
the goal is educational ylos.
the ducation and arted text from the training masked self attention and feed forward layer normalization make training masked self attention and feed forward layer normalization make training more stable.
the goal is educational views en embedding masked self attention and feed forward layer normalization make training masked
```

작은 character-level 모델이기 때문에 완전한 문장을 항상 만들지는 못하지만, 학습 데이터에 등장한 `finance`, `attention`, `training loss`, `github repository`, `model` 같은 패턴을 점점 따라 하게 됩니다.

---

## 10. 직접 샘플 생성하기

```bash
python sample.py \
  --prompt "in finance," \
  --max_new_tokens 500 \
  --temperature 0.45 \
  --top_k 8
```

---

## 11. 한계와 개선 방향

이 프로젝트는 교육용 tiny GPT 구현입니다. 따라서 실제 GPT-2처럼 대규모 데이터와 대규모 파라미터를 사용하지 않습니다.

개선하려면 다음을 시도할 수 있습니다.

1. 더 긴 외부 텍스트 데이터셋 사용
2. `n_layer`, `n_embd`, `block_size` 증가
3. 더 오래 학습
4. character-level tokenizer 대신 BPE tokenizer 적용
5. validation perplexity 추가 보고

---

## 12. 참고

- Karpathy, Neural Networks: Zero to Hero
- Karpathy, makemore
- Vaswani et al. (2017), Attention Is All You Need
- PyTorch
