

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

from preprocessing import clean_text

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Emotion Lens",
    page_icon="🫧",
    layout="centered",
    initial_sidebar_state="expanded",
)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

# Emotion -> (accent color, emoji) — used for theming the result
EMOTION_STYLE = {
    "joy":      {"color": "#E8A93C", "emoji": "😄"},
    "sadness":  {"color": "#4C6FA0", "emoji": "😢"},
    "anger":    {"color": "#C1443C", "emoji": "😠"},
    "fear":     {"color": "#6B5B95", "emoji": "😨"},
    "love":     {"color": "#D6668B", "emoji": "💛"},
    "surprise": {"color": "#3FA796", "emoji": "😲"},
}

# --------------------------------------------------------------------------
# Custom styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;600&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, .emotion-title {
        font-family: 'Fraunces', serif;
    }
    .app-header {
        text-align: center;
        padding: 0.5rem 0 1.2rem 0;
    }
    .app-header h1 {
        font-size: 2.3rem;
        margin-bottom: 0.1rem;
    }
    .app-header p {
        color: #6b6b6b;
        font-size: 0.95rem;
    }
    .result-card {
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-top: 1rem;
        margin-bottom: 1.2rem;
        color: white;
    }
    .result-card .emotion-title {
        font-size: 1.9rem;
        margin: 0;
        text-transform: capitalize;
    }
    .result-card .confidence-text {
        opacity: 0.9;
        font-size: 0.95rem;
        margin-top: 0.2rem;
    }
    .stTextArea textarea {
        border-radius: 10px;
        font-size: 1rem;
    }
    .footer-note {
        text-align: center;
        color: #999;
        font-size: 0.8rem;
        margin-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Model loading (cached)
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    missing = [
        name for name in ["tfidf_vectorizer.pkl", "logistic_model.pkl", "label_map.pkl"]
        if not (ARTIFACTS_DIR / name).exists()
    ]
    if missing:
        return None

    with open(ARTIFACTS_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open(ARTIFACTS_DIR / "logistic_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ARTIFACTS_DIR / "label_map.pkl", "rb") as f:
        label_map = pickle.load(f)

    return vectorizer, model, label_map["id_to_label"]


artifacts = load_artifacts()

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1>🫧 Emotion Lens</h1>
        <p>Type a sentence and see the emotion it carries — powered by TF-IDF + Logistic Regression</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if artifacts is None:
    st.error(
        "Model artifacts not found. Please run `python train_model.py` first "
        "(this generates the `artifacts/` folder with the trained vectorizer and model)."
    )
    st.stop()

vectorizer, model, id_to_label = artifacts

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.write(
        "This app classifies text into one of six emotions: "
        "**joy, sadness, anger, fear, love, surprise**."
    )
    st.write(
        "**Pipeline:**\n"
        "1. Lowercase + clean text\n"
        "2. Remove punctuation, digits, non-ASCII\n"
        "3. Remove stopwords\n"
        "4. TF-IDF vectorization\n"
        "5. Logistic Regression classifier"
    )
    st.divider()
    st.caption("Model trained on the `train.txt` emotion dataset (16,000 labeled sentences).")

# --------------------------------------------------------------------------
# Session state for history
# --------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
example_sentences = [
    "I can't believe how happy I am right now!",
    "I feel so alone and hopeless tonight.",
    "This makes me absolutely furious.",
    "I'm terrified of what might happen next.",
    "You mean everything to me.",
    "I did not see that coming at all!",
]

with st.form("predict_form"):
    text_input = st.text_area(
        "What's on your mind?",
        placeholder="e.g. I just got some amazing news and I can't stop smiling!",
        height=120,
    )
    col1, col2 = st.columns([1, 1])
    with col1:
        submitted = st.form_submit_button("Detect emotion", use_container_width=True, type="primary")
    with col2:
        example_clicked = st.form_submit_button("Try a random example", use_container_width=True)

if example_clicked:
    import random
    text_input = random.choice(example_sentences)
    submitted = True

# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
if submitted:
    if not text_input or not text_input.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(text_input)

        if not cleaned.strip():
            st.warning(
                "After cleaning, no meaningful words were left to analyze. "
                "Try a longer or more descriptive sentence."
            )
        else:
            vector = vectorizer.transform([cleaned])
            pred_id = model.predict(vector)[0]
            pred_label = id_to_label[pred_id]
            probs = model.predict_proba(vector)[0]

            style = EMOTION_STYLE.get(pred_label, {"color": "#555", "emoji": "🙂"})
            confidence = probs[pred_id] * 100

            st.markdown(
                f"""
                <div class="result-card" style="background-color:{style['color']};">
                    <p class="emotion-title">{style['emoji']} {pred_label}</p>
                    <p class="confidence-text">Confidence: {confidence:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Probability breakdown chart
            prob_df = pd.DataFrame(
                {
                    "emotion": [id_to_label[i] for i in range(len(probs))],
                    "probability": probs,
                }
            ).sort_values("probability", ascending=False)

            chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("probability:Q", axis=alt.Axis(format="%"), title="Probability"),
                    y=alt.Y("emotion:N", sort="-x", title=None),
                    color=alt.Color(
                        "emotion:N",
                        scale=alt.Scale(
                            domain=list(EMOTION_STYLE.keys()),
                            range=[v["color"] for v in EMOTION_STYLE.values()],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("emotion:N", title="Emotion"),
                        alt.Tooltip("probability:Q", format=".1%", title="Probability"),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(chart, use_container_width=True)

            with st.expander("See cleaned text passed to the model"):
                st.code(cleaned, language=None)

            # Save to history
            st.session_state.history.insert(
                0, {"text": text_input, "emotion": pred_label, "confidence": f"{confidence:.1f}%"}
            )
            st.session_state.history = st.session_state.history[:10]

# --------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------
if st.session_state.history:
    st.divider()
    st.subheader("Recent predictions")
    st.dataframe(
        pd.DataFrame(st.session_state.history),
        use_container_width=True,
        hide_index=True,
    )

st.markdown(
    '<p class="footer-note">Built with Streamlit · scikit-learn TF-IDF + Logistic Regression</p>',
    unsafe_allow_html=True,
)
