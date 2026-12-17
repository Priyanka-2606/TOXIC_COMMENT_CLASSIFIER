# Toxic Comment Classification (Multi-label)

A machine learning project that detects **six types of toxicity** in comments. A single comment can belong to several categories at once, so this is a **multi-label** problem, not a multi-class one.

**Labels:** `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`

The project includes the full training notebook and a script for predicting on new text.

---

## Features

- Text cleaning (contractions, URLs, IP addresses, repeated letters, digits)
- Word and character TF-IDF features, plus length, caps-ratio and exclamation-count columns
- Five models compared on the same features: Logistic Regression, Linear SVC, SGD, Complement Naive Bayes, XGBoost
- Hyperparameter tuning of the best model with Optuna
- **Per-label thresholds** tuned on validation data (F-beta, favouring recall)
- Honest evaluation: train / validation / test split, test set used once
- Saved pipeline (`.pkl`) containing only plain scikit-learn objects

---

## Project structure

```
.
├── toxic_comment_project_updated.ipynb   # training, comparison, tuning, evaluation, saving
├── predict.py                            # load the saved model and predict from code / terminal
├── train.csv                             # NOT included, download from Kaggle (see below)
├── toxic_project/
│   └── toxic_pipeline.pkl                # NOT included, created by running the notebook
├── requirements.txt
└── README.md
```

---

## Dataset

[Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (Kaggle).

The dataset is **not included** in this repository (large file, and it belongs to Kaggle). To get it:

1. Create a free Kaggle account and open the competition page above.
2. Click **Join Competition / Late Submission** and accept the rules (required to download).
3. Download the data and unzip it. Copy **`train.csv`** into the project folder, next to the notebook.

Or with the Kaggle command line tool:

```bash
pip install kaggle
kaggle competitions download -c jigsaw-toxic-comment-classification-challenge
```

(unzip the result, and make sure `train.csv` ends up next to the notebook.)

---

## The trained model (`.pkl`)

The trained model file is **not included** in this repository. You create it yourself by running the notebook:

1. Put `train.csv` next to `toxic_comment_project_updated.ipynb`.
2. Run all cells. Near the end, the notebook saves the model to `toxic_project/toxic_pipeline.pkl`.
3. After that, `predict.py` works.

Running `predict.py` before this step will fail with a "file not found" error, because the model does not exist yet.

> Note: the model comparison step is slow (it took about 32 minutes in my run). To speed it up, lower `CMP_SIZE` or remove some models from `DEFAULTS` in the notebook.

---

## How it works

1. **Clean** the text and build extra numeric features (`build_X`).
2. **Vectorize** with a `ColumnTransformer`: word TF-IDF (1-2 grams), character TF-IDF (2-5 grams), and scaled numeric columns.
3. **Train** one binary classifier per label using `OneVsRestClassifier`.
4. **Compare** the five models by mean PR-AUC on the validation set.
5. **Tune** the winning model with Optuna.
6. **Pick one threshold per label** on validation data, then report precision, recall and F-beta on the test set.
7. **Save** the pipeline, thresholds and labels with `joblib`.

Why per-label thresholds? The labels are heavily imbalanced (for example `threat` is very rare), so a fixed 0.5 cutoff works poorly. Each label gets its own cutoff.

---

## Installation

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

---

## Usage

### 1. Train the model (required first step)

Get `train.csv` (see Dataset above), place it next to the notebook and run `toxic_comment_project_updated.ipynb`. The last cells save the model to `toxic_project/toxic_pipeline.pkl`.

### 2. Predict from the terminal

```bash
python predict.py "you are a stupid idiot, shut up"
```

### 3. Predict from Python

```python
from predict import predict_text, predict_detailed

predict_text("hello how are you")
predict_detailed("you are a stupid idiot")   # includes the score for each label
```

---

## Results

### Model comparison

Trained on a 40,000-row subsample, scored on the validation set, ranked by mean PR-AUC. Precision and recall use per-label thresholds tuned on the same validation data, so treat them as optimistic.

| Model | Mean ROC-AUC | Mean PR-AUC | Precision | Recall |
|---|---|---|---|---|
| **Logistic Regression** | **0.9825** | **0.6595** | 0.5618 | 0.7337 |
| Linear SVC | 0.9804 | 0.6552 | 0.5465 | 0.7455 |
| XGBoost | 0.9761 | 0.6314 | 0.5408 | 0.7126 |
| SGD | 0.8251 | 0.4455 | 0.4867 | 0.6446 |
| Complement Naive Bayes | 0.9042 | 0.4455 | 0.3702 | 0.5438 |

**Best model:** Logistic Regression, tuned with Optuna to `C = 1.62`, `class_weight = "balanced"`.

### Final test-set results

Thresholds were chosen on the validation set. The numbers below are measured on the held-out test set, which was used only once, at the end.

| Label | Precision | Recall | F1.5 |
|---|---|---|---|
| toxic | 0.735 | 0.844 | 0.807 |
| severe_toxic | 0.345 | 0.784 | 0.564 |
| obscene | 0.770 | 0.860 | 0.830 |
| threat | 0.317 | 0.714 | 0.515 |
| insult | 0.651 | 0.838 | 0.770 |
| identity_hate | 0.357 | 0.664 | 0.525 |

**Macro average:** precision 0.529, recall 0.784

**Test mean ROC-AUC:** 0.9866  |  **Test mean PR-AUC:** 0.6831

Rare labels (`severe_toxic`, `threat`, `identity_hate`) have much lower precision than the common ones. They have far fewer positive examples in the data.

---

## Limitations

- **Label correlation.** In this dataset `toxic`, `obscene` and `insult` very often appear together, so the model tends to flag them together for rude text. Labels are trained independently and do not model this overlap.
- **Rare labels** (`threat`, `identity_hate`, `severe_toxic`) have few positive examples, so their scores are less stable.
- **Cleaning must stay identical** between training and prediction. The cleaning functions are not stored in the `.pkl`, so `predict.py` contains a copy. If you change the cleaning in one place, change it in the other.
- The model reflects biases present in the training data and should not be the only tool used for moderation decisions.

---

## Future improvements

- Model label dependencies (classifier chains or a neural model)
- Probability calibration for more interpretable scores
- Transformer-based models (e.g. fine-tuned BERT) for comparison
- Evaluation on out-of-domain text

---

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Optuna, joblib
