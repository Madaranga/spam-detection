# Spam Email/SMS Classifier

A machine learning project that classifies messages as **spam** or **ham** (not spam) using TF-IDF text vectorization and scikit-learn. Built as a hands-on project to learn the end-to-end ML pipeline: data cleaning, EDA, feature engineering, model comparison, and deployment via pickled models.

## Overview

- **Dataset:** 5,572 labeled messages (`email.csv`) — ~4,825 ham, ~747 spam
- **Feature extraction:** TF-IDF (unigrams + bigrams, 5,000 max features, English stop words removed)
- **Models compared:** Naive Bayes, Logistic Regression, Linear SVM, Random Forest, Decision Tree, Gradient Boosting, KNN — each tuned with `RandomizedSearchCV` (5-fold cross-validation, optimizing F1 score)
- **Evaluation:** Accuracy, Precision, Recall, F1, ROC AUC, and a confusion matrix on a held-out test set

## Project Structure

```
SPAMEMAIL/
├── email.csv                  # Dataset (message text + ham/spam label)
├── spam_detection.ipynb       # Full training pipeline notebook
├── span_classifier.pkl        # Trained classifier (best model, pickled)
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer (pickled)
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## Usage

### Train the model
Open `spam_detection.ipynb` in Jupyter and run all cells top to bottom. This will re-run the full pipeline (clean data → vectorize → train & tune 7 models → evaluate → save the best one as `span_classifier.pkl` and `tfidf_vectorizer.pkl`).

### Classify a new message
```python
import pickle

with open("span_classifier.pkl", "rb") as f:
    model = pickle.load(f)
with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

email = ["Congratulations! You've won a free cruise. Call now to claim your prize."]
prediction = model.predict(vectorizer.transform(email))[0]

print("Spam" if prediction == 1 else "Ham")
```

## Pipeline Summary

1. **Load & clean data** — drop malformed rows, remove duplicates, check for nulls
2. **Exploratory analysis** — class balance, message length, and word count distributions between spam/ham
3. **Label encoding** — `ham → 0`, `spam → 1`
4. **Train/test split** — 80/20, stratified to preserve class balance
5. **TF-IDF vectorization** — fit only on training data to avoid leakage
6. **Model training & tuning** — 7 candidate models, hyperparameter search via `RandomizedSearchCV`
7. **Evaluation** — compare models by F1 score and ROC AUC; inspect confusion matrix of the winner
8. **Save** — pickle the best model and the fitted vectorizer for reuse

## Notes / Limitations

- Trained on SMS-style spam (prize/gift-card language); may not generalize well to other spam styles like phishing/bank-scam emails without additional training examples.
- The two `.pkl` files must always be used together — the vectorizer defines the exact feature space the model was trained on.

## License

For educational purposes.
