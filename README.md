# Emotion Lens 🫧 — Emotion Detection with Streamlit

A text emotion classifier (joy, sadness, anger, fear, love, surprise) built with
**TF-IDF vectorization + Logistic Regression**, wrapped in a Streamlit UI.

This project reproduces the exact preprocessing and modeling pipeline from the
original `Emotion_detection_NLP.ipynb` notebook, choosing the TF-IDF +
Logistic Regression combination (the best-performing model in the notebook) as
the final deployed model.

## Project structure

```
emotion_app/
├── app.py                 # Streamlit UI (loads trained model, runs inference)
├── train_model.py         # Trains TF-IDF vectorizer + Logistic Regression, saves artifacts
├── preprocessing.py        # Shared text-cleaning logic (used by both training & app)
├── train.txt               # Dataset ("<sentence>;<emotion>" per line)
├── requirements.txt
├── artifacts/               # Created after running train_model.py
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_model.pkl
│   ├── label_map.pkl
│   └── metrics.json
└── README.md
```

## How it works

1. **Preprocessing** (`preprocessing.py`): lowercase → remove punctuation →
   remove digits → remove non-ASCII characters → remove English stopwords.
2. **Vectorization**: `sklearn.feature_extraction.text.TfidfVectorizer`
3. **Model**: `sklearn.linear_model.LogisticRegression`
4. **UI** (`app.py`): text box → cleans input → transforms with the saved
   TF-IDF vectorizer → predicts with the saved Logistic Regression model →
   shows the predicted emotion, confidence, and a probability breakdown chart.

## Run locally

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (creates the artifacts/ folder)
python train_model.py

# 4. Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Deploy to Streamlit Community Cloud

1. Push this whole folder to a **public GitHub repository**, including the
   `train.txt` dataset **and** the `artifacts/` folder produced by
   `train_model.py` (commit the trained `.pkl` files so the app doesn't need
   to retrain on every deploy).
   - If you'd rather not commit large `.pkl` files, you can instead call
     `train_model.py` at app startup — see the note at the bottom of this file.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click **"New app"**, select your repository, branch, and set the main file
   path to `app.py`.
4. Click **Deploy**. Streamlit Cloud will install `requirements.txt`
   automatically and launch the app.

### Note on NLTK data on Streamlit Cloud
`preprocessing.py` automatically downloads the required NLTK `stopwords`
corpus on first import if it isn't already present, so no extra setup step is
required on Streamlit Cloud.

### Optional: train at deploy time instead of committing artifacts
If you don't want to commit the `.pkl` files, add this to the very top of
`app.py` (after the imports) so the model trains once when the app boots:

```python
import subprocess
from pathlib import Path

if not (Path(__file__).parent / "artifacts" / "logistic_model.pkl").exists():
    subprocess.run(["python", "train_model.py"], check=True)
```

Note this will make the first app load slower (a minute or two) while it
trains on the 16,000-row dataset.

## Retraining on new / different data
Replace `train.txt` with your own file (same `"<text>;<label>"` format) and
re-run `python train_model.py`. The label mapping is derived automatically
from the unique labels found in the file.
