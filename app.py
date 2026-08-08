import streamlit as st
import joblib

# Load saved models
fake_classifier = joblib.load("models/fake_classifier.pkl")
bias_classifier = joblib.load("models/bias_classifier.pkl")
tfidf = joblib.load("models/tfidf.pkl")

# Page settings
st.set_page_config(
    page_title="AI Misinformation & Bias Analyzer",
    page_icon="📰",
    layout="centered"
)

st.title("📰 AI Misinformation & Bias Analyzer")
st.write("Enter a news article below to analyze whether it is fake and whether it contains bias.")

# User input
text = st.text_area(
    "Enter news/article text:",
    height=250,
    placeholder="Paste the news article here..."
)

# Analyze button
if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter some news text first.")

    else:
        # Convert text into TF-IDF features
        text_tfidf = tfidf.transform([text])

        # Fake/Real prediction
        fake_prediction = fake_classifier.predict(text_tfidf)[0]

        # Bias prediction
        bias_prediction = bias_classifier.predict(text_tfidf)[0]

        st.subheader("🔍 Analysis Result")

        # Fake news result
        st.write("### 📰 Misinformation Detection")

        if str(fake_prediction).lower() in ["fake", "1", "true"]:
            st.error("🔴 This article is predicted to be FAKE.")
        else:
            st.success("🟢 This article is predicted to be REAL.")

        # Bias result
        st.write("### ⚖️ Bias Detection")

        st.info(f"Bias classification: **{bias_prediction}**")