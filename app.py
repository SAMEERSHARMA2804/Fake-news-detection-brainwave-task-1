import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detector")
st.write("Train a text classifier using a labelled news CSV, then check an article.")
st.info("Upload a CSV containing two columns: text and label. Labels should be FAKE/REAL or 0/1. The original repository does not include the training CSV, so the app accepts your dataset here.")

training_file = st.file_uploader("Upload labelled news dataset (CSV)", type=["csv"])
if training_file is None:
    st.stop()

try:
    df = pd.read_csv(training_file)
    if not {"text", "label"}.issubset(df.columns):
        st.error("CSV must contain 'text' and 'label' columns.")
        st.stop()
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(str).str.strip().str.upper().replace({"0": "FAKE", "1": "REAL"})
    df = df[df["label"].isin(["FAKE", "REAL"])]
    if df["label"].nunique() != 2 or len(df) < 10:
        st.error("The dataset needs at least 10 usable rows and examples from both FAKE and REAL classes.")
        st.stop()
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.95, min_df=1, ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(df["text"], df["label"])
    st.success(f"Model trained on {len(df):,} labelled articles.")
except Exception as exc:
    st.error("Could not load or train from this dataset. Check the CSV format.")
    st.caption(str(exc))
    st.stop()

article = st.text_area("Paste a news article", height=220, placeholder="Paste the article text here...")
if st.button("Check article", type="primary"):
    if len(article.strip()) < 30:
        st.warning("Enter a longer article (at least 30 characters).")
    else:
        prediction = model.predict([article])[0]
        probabilities = model.predict_proba([article])[0]
        confidence = float(max(probabilities))
        st.metric("Model classification", prediction, f"Model confidence: {confidence:.1%}")
        st.caption("This is an educational text-classification demo, not a fact-checking service. Verify claims with reliable sources.")
