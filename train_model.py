

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from preprocessing import clean_text

DATA_PATH = Path("train.txt")
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH, sep=";", header=None, names=["text", "emotion"])
    df = df.dropna()

    # Preserve the same label-encoding order as the original notebook
    # (order of first appearance of each emotion in the file).
    unique_emotions = list(df["emotion"].unique())
    label_map = {emotion: idx for idx, emotion in enumerate(unique_emotions)}
    inverse_label_map = {idx: emotion for emotion, idx in label_map.items()}

    df["emotion_id"] = df["emotion"].map(label_map)

    print("Cleaning text (lowercase, remove punctuation/digits/non-ascii/stopwords)...")
    df["clean_text"] = df["text"].apply(clean_text)

    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_text"], df["emotion_id"], test_size=0.2, random_state=42
    )

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer()
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train_tfidf, y_train)

    preds = model.predict(x_test_tfidf)
    acc = accuracy_score(y_test, preds)
    report = classification_report(
        y_test, preds, target_names=[inverse_label_map[i] for i in sorted(inverse_label_map)]
    )
    print(f"Test accuracy: {acc:.4f}")
    print(report)

    print("Saving artifacts...")
    with open(ARTIFACTS_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(ARTIFACTS_DIR / "logistic_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(ARTIFACTS_DIR / "label_map.pkl", "wb") as f:
        pickle.dump({"label_to_id": label_map, "id_to_label": inverse_label_map}, f)

    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump({"test_accuracy": acc, "classification_report": report}, f, indent=2)

    print("Done. Artifacts saved to ./artifacts")


if __name__ == "__main__":
    main()
