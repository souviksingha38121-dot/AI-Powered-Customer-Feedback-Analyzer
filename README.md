# AI-Powered Customer Feedback Analyzer

One customer-feedback dataset, three supervised-learning tasks, one app. Paste a customer review and get:

| Output | Target column | Model |
|---|---|---|
| Sentiment (Positive / Neutral / Negative) | `sentiment` | TF-IDF + Logistic Regression |
| Complaint type (8 categories) | `complaint_type` | TF-IDF + Logistic Regression |
| Priority (Low / Medium / High) | `priority` | TF-IDF + metadata + Logistic Regression, plus an ANN (Keras / MLP) |

## Dataset
`data/customer_feedback.csv` - 30,000 rows: `feedback_id, feedback_text, sentiment, complaint_type, priority, channel, customer_type, order_value, days_as_customer`. No missing values. Only ~2,150 unique texts (templated) - this is why sentiment/complaint are trivially separable. See the report.

## Workflow
1. **Inspect & EDA** (`notebooks/data_analysis.ipynb`, `src/eda.py` -> `reports/figures/`)
2. **Preprocess:** text cleaning (lowercase, strip punctuation, stop-words with negations kept); `log1p` + `StandardScaler` for `order_value` / `days_as_customer`; one-hot for `channel` / `customer_type`.
3. **NLP:** TF-IDF (1-2-grams, sublinear tf); Bag-of-Words shown for comparison.
4. **Models:** NaiveBayes / LinearSVC / LogReg / RandomForest compared with 5-fold CV; GridSearchCV tuning.
5. **ANN:** 128-ReLU -> Dropout -> 64-ReLU -> Dropout -> 3-softmax, Adam, cross-entropy, early stopping (`src/train_ann.py`).
6. **Evaluate:** accuracy, precision, recall, F1, confusion matrices (`reports/evaluation_report.md`).
7. **Save:** joblib pipelines (+ `.keras` model) in `models/`. **App:** Streamlit.

## Results (6,000-row test set)
| Task | Accuracy | Macro-F1 |
|---|---|---|
| Sentiment | 1.000 | 1.000 |
| Complaint type | 1.000 | 1.000 |
| Priority - Logistic Regression | 0.479 | 0.452 |
| Priority - ANN (sklearn MLP, same architecture) | 0.476 | 0.439 |

Priority is only weakly predictable from this data (the ceiling from sentiment + complaint type alone is 48.7%); every model reaches ~48% vs 33% chance. Details and caveats: `reports/evaluation_report.md`.

## Setup & usage
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# models are already included in models/. To retrain from scratch (≈2 min):
python -m src.eda            # figures
python -m src.train_ml       # sentiment, complaint, priority + MLP baseline + metrics
python -m src.robustness     # grouped-text leakage check
python -m src.train_ann      # Keras ANN -> models/priority_ann.keras  (needs TensorFlow)

streamlit run app.py         # launch the app
```
Run everything from the project root. If `models/priority_ann.keras` is missing (or TensorFlow is not installed) the app uses the scikit-learn MLP for the ANN prediction.

## Important notes
* The Keras model file is **not included**: it could not be trained in the environment this project was generated in. Run `python -m src.train_ann` once.
* Notebooks are saved without outputs - run them.
* Add app screenshots here after launching the app.

## Project structure
```
data/customer_feedback.csv
notebooks/  data_analysis.ipynb  nlp_models.ipynb  ann_model.ipynb
src/        config.py text_utils.py pipelines.py eda.py train_ml.py train_ann.py robustness.py predict.py
models/     sentiment_pipeline.pkl complaint_model.pkl priority_model.pkl priority_ann_preprocessor.pkl priority_mlp.pkl
reports/    evaluation_report.md metrics.json model_comparison.csv robustness.json figures/
app.py  requirements.txt  README.md
```

## How one input flows through the app
text -> `clean_text` -> TF-IDF -> sentiment model / complaint model (probabilities -> label + confidence); text + channel/customer type/scaled numbers -> priority model and ANN -> label + confidence -> shown on screen. Models are loaded once with `joblib` and cached.
