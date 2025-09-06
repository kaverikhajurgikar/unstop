import joblib
import re
import argparse

MODEL_PATH = "models/email_clf.joblib"

def preprocess_text(text):
    s = (text or "").lower()
    s = re.sub(r"http\S+|www\S+", " ", s)
    s = re.sub(r"\S+@\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    parser = argparse.ArgumentParser(description="Predict category for a support email")
    parser.add_argument("-t", "--text", type=str, help="Email subject+body text", required=False)
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)

    if args.text:
        txt = preprocess_text(args.text)
        pred = model.predict([txt])[0]
        proba = max(model.predict_proba([txt])[0])
        print(f"Predicted label: {pred} (confidence: {proba:.2f})")
    else:
        sample = "Urgent: I was charged twice for my subscription, please refund"
        txt = preprocess_text(sample)
        pred = model.predict([txt])[0]
        proba = max(model.predict_proba([txt])[0])
        print("Sample email:", sample)
        print(f"Predicted label: {pred} (confidence: {proba:.2f})")

if __name__ == "__main__":
    main()
