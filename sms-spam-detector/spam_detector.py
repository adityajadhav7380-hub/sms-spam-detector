"""
SMS Spam Detection using NLP + Naive Bayes
Libraries: NLTK, Scikit-learn, Pandas

Run:
    pip install pandas scikit-learn nltk
    python spam_detector.py
"""

import io
import os
import re
import urllib.request
import zipfile

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_FILE = "SMSSpamCollection"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()


# ---------- 1. Load dataset ----------
def load_data():
    """Loads the SMS Spam Collection (downloads it automatically the first time)."""
    if not os.path.exists(DATA_FILE):
        print("Downloading dataset...")
        try:
            with urllib.request.urlopen(DATA_URL) as resp:
                with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                    z.extract("SMSSpamCollection")
        except Exception as e:
            raise SystemExit(
                f"Could not download dataset ({e}).\n"
                "Download it manually from:\n"
                "https://archive.ics.uci.edu/dataset/228/sms+spam+collection\n"
                "and place the file 'SMSSpamCollection' next to this script."
            )
    df = pd.read_csv(DATA_FILE, sep="\t", header=None, names=["label", "message"])
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


# ---------- 2. Preprocess text ----------
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)  # keep letters only
    words = [stemmer.stem(w) for w in text.split() if w not in STOP_WORDS]
    return " ".join(words)


# ---------- 3. Train model ----------
def train(df):
    df["clean"] = df["message"].apply(preprocess)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label_num"], test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Evaluate
    preds = model.predict(X_test_vec)
    print(f"\nAccuracy: {accuracy_score(y_test, preds) * 100:.2f}%")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification Report:\n",
          classification_report(y_test, preds, target_names=["Not Spam", "Spam"]))
    return model, vectorizer


# ---------- 4. Predict ----------
def predict(message, model, vectorizer):
    vec = vectorizer.transform([preprocess(message)])
    return "Spam" if model.predict(vec)[0] == 1 else "Not Spam"


if __name__ == "__main__":
    data = load_data()
    print(f"Loaded {len(data)} messages")
    print(data["label"].value_counts())

    model, vectorizer = train(data)

    print("\n--- Try your own messages (type 'quit' to exit) ---")
    while True:
        msg = input("\nEnter SMS: ").strip()
        if msg.lower() == "quit":
            break
        if msg:
            print("Result:", predict(msg, model, vectorizer))
