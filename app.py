import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/fake_or_real_news.csv")
df['label'] = df['label'].map({'FAKE': 0, 'REAL': 1})

# TF-IDF and model
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X = vectorizer.fit_transform(df['text'])
model = LogisticRegression()
model.fit(X, df['label'])

# Streamlit UI
st.title("📰 Fake News Detector")
st.write("Enter news content to detect if it's real or fake:")

user_input = st.text_area("Enter News Article Text:")

if st.button("Check"):
    tf_input = vectorizer.transform([user_input])
    prediction = model.predict(tf_input)[0]
    st.success("✅ REAL News" if prediction == 1 else "🚫 FAKE News")
