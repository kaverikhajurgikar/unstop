# train_email_classifier.py
import os
import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Paths
DATA_PATH = "data/support_emails.csv"
LABELED_PATH = "data/support_emails_labeled.csv"
MODEL_PATH = "models/email_clf.joblib"

Path("models").mkdir(parents=True, exist_ok=True)

# 1) Load dataset
df = pd.read_csv(DATA_PATH)

# Build text from subject + body (works even if columns missing)
if "subject" in df.columns:
    subj = df["subject"].fillna("").astype(str)
else:
    subj = pd.Series([""] * len(df))

if "body" in df.columns:
    body = df["body"].fillna("").astype(str)
else:
    body = pd.Series([""] * len(df))

df["text"] = (subj + " . " + body).str.strip()

# 2) Keyword-based auto-labeling
label_keywords = {
    "billing": ["billing", "invoice", "payment", "refund", "pricing", "charged"],
    "login": ["log in", "login", "sign in", "unable to log", "cannot log", "password", "reset"],
    "subscription": ["subscription", "subscribe", "cancel subscription", "plan", "renewal"],
    "integration": ["api", "integration", "integrate", "webhook"],
    "verification": ["verification", "verify account", "verify"],
    "access_blocked": ["blocked", "access blocked", "access denied", "locked"],
    "general": ["question", "general query", "help required", "support", "help"]
}

def assign_label(text):
    txt = (text or "").lower()
    for label, kws in label_keywords.items():
        for kw in kws:
            if re.search(r"\b" + re.escape(kw) + r"\b", txt):
                return label
    return "other"

df["label"] = df["text"].apply(assign_label)

# 3) Preprocessing
def preprocess_text(text):
    if pd.isna(text):
        return ""
    s = text.lower()
    s = re.sub(r"http\S+|www\S+", " ", s)
    s = re.sub(r"\S+@\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

df["clean_text"] = df["text"].apply(preprocess_text)

# Save labeled dataset (makes repo look realistic)
df.to_csv(LABELED_PATH, index=False)
print(f"Labeled dataset saved to {LABELED_PATH}")

# 4) Train/test split
X = df["clean_text"].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5) Pipeline: TF-IDF + Logistic Regression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english", min_df=1)),
    ("clf", LogisticRegression(max_iter=1000))
])

print("Training model...")
pipeline.fit(X_train, y_train)

# 6) Evaluate
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification report:\n", classification_report(y_test, y_pred))

# 7) Save model
joblib.dump(pipeline, MODEL_PATH)
print("Saved trained model to:", MODEL_PATH)
