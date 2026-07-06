import os
import streamlit as st
import pickle
import numpy as np
import time
import docx
import PyPDF2
import pandas as pd
import plotly.express as px
import json

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="AI vs Human Writing Analyzer",
    layout="centered"
)

# -------------------------------------------------
# Paths
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")
metrics_path = os.path.join(BASE_DIR, "model_metrics.json")
conf_matrix_path = os.path.join(BASE_DIR, "confusion_matrix.png")

# -------------------------------------------------
# Load Model & Assets
# -------------------------------------------------
with open(model_path, "rb") as f:
    model = pickle.load(f)

with open(vectorizer_path, "rb") as f:
    vectorizer = pickle.load(f)

with open(metrics_path, "r") as f:
    model_metrics = json.load(f)

# -------------------------------------------------
# Styling
# -------------------------------------------------
st.markdown("""
<style>
.block-container { padding-top: 1.5rem; }

body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: #f1f5f9;
}

.main-box {
    background-color: #111827;
    padding: 2rem;
    border-radius: 20px;
}

.divider {
    height: 1px;
    background-color: #334155;
    margin: 1.5rem 0;
}

.verdict-box {
    padding: 1.8rem;
    border-radius: 16px;
    background-color: #1e293b;
    text-align: center;
    font-size: 1.6rem;
    font-weight: 700;
}

.explanation-box {
    padding: 1.2rem;
    border-radius: 14px;
    background-color: #0f172a;
    font-size: 1rem;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# UI Start
# -------------------------------------------------
st.markdown("<div class='main-box'>", unsafe_allow_html=True)

st.title("AI vs Human Writing Analyzer")
st.markdown("### Plagiarism & Authorship Detection System")

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

# -------------------------------------------------
# Input Section
# -------------------------------------------------
st.subheader("Input Text")

uploaded_file = st.file_uploader(
    "Upload (.txt, .docx, .pdf) or enter text manually",
    type=["txt", "docx", "pdf"]
)

user_input = ""

if uploaded_file:
    if uploaded_file.type == "text/plain":
        user_input = uploaded_file.read().decode("utf-8")

    elif "wordprocessingml" in uploaded_file.type:
        doc = docx.Document(uploaded_file)
        user_input = "\n".join([p.text for p in doc.paragraphs])

    elif uploaded_file.type == "application/pdf":
        reader = PyPDF2.PdfReader(uploaded_file)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                user_input += text

    st.text_area("Extracted Text", user_input, height=200)

else:
    user_input = st.text_area("Enter text here...", height=200)

analyze = st.button("Run Analysis")

# -------------------------------------------------
# Analysis
# -------------------------------------------------
if analyze and user_input.strip() != "":

    with st.spinner("Analyzing writing patterns..."):
        time.sleep(1)

        vector = vectorizer.transform([user_input])
        probs = model.predict_proba(vector)[0]

        ai_prob = probs[0] * 100
        human_prob = probs[1] * 100

        confidence = max(ai_prob, human_prob)
        difference = abs(ai_prob - human_prob)

        # Writing statistics
        word_count = len(user_input.split())
        char_count = len(user_input)
        sentences = [s for s in user_input.split('.') if s.strip() != ""]
        avg_sentence_length = word_count / max(len(sentences), 1)
        unique_words = len(set(user_input.lower().split()))
        lexical_diversity = unique_words / max(word_count, 1)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Likelihood
    st.subheader("Analysis Results")

    col1, col2 = st.columns(2)
    col1.metric("AI Likelihood", f"{ai_prob:.2f}%")
    col2.metric("Human Likelihood", f"{human_prob:.2f}%")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Pie Chart
    st.subheader("Probability Distribution")

    df_chart = pd.DataFrame({
        "Category": ["AI", "Human"],
        "Probability": [ai_prob, human_prob]
    })

    fig = px.pie(
        df_chart,
        values="Probability",
        names="Category",
        hole=0.5,
        color_discrete_sequence=["#6366f1", "#10b981"]
    )

    fig.update_layout(
        paper_bgcolor="#111827",
        font_color="#f1f5f9"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Writing Indicators
    st.subheader("Writing Pattern Indicators")

    col3, col4 = st.columns(2)
    col3.metric("Word Count", word_count)
    col4.metric("Avg Sentence Length", round(avg_sentence_length, 2))

    col5, col6 = st.columns(2)
    col5.metric("Lexical Diversity", round(lexical_diversity, 2))
    col6.metric("Unique Words", unique_words)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Confidence
    st.subheader("Model Confidence")
    st.progress(int(confidence))
    st.write(f"Confidence Level: {confidence:.2f}%")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Verdict Logic
    st.subheader("Final Verdict")

    if difference < 8:
        verdict = "Mixed Writing Pattern"
        explanation = "Classification margin is small. The text shares characteristics of both AI and human writing."

    elif ai_prob > human_prob and lexical_diversity < 0.45:
        verdict = "High Probability of AI-Generated Content"
        explanation = "Low vocabulary variation and structural consistency suggest AI patterns."

    elif human_prob > ai_prob and lexical_diversity > 0.5:
        verdict = "Likely Human-Written Content"
        explanation = "Higher lexical diversity and variation align with human authorship."

    else:
        verdict = "Moderate AI Alignment"
        explanation = "Model confidence suggests AI influence, but not conclusively."

    st.markdown(f"<div class='verdict-box'>{verdict}</div>", unsafe_allow_html=True)

    st.subheader("Explanation")
    st.markdown(f"<div class='explanation-box'>{explanation}</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Model Performance
    st.subheader("Model Performance Evaluation")

    col7, col8 = st.columns(2)
    col7.metric("Accuracy", f"{model_metrics['accuracy']*100:.2f}%")
    col8.metric("F1 Score", f"{model_metrics['f1_score']*100:.2f}%")

    col9, col10 = st.columns(2)
    col9.metric("Precision", f"{model_metrics['precision']*100:.2f}%")
    col10.metric("Recall", f"{model_metrics['recall']*100:.2f}%")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    st.image(conf_matrix_path)

st.markdown("</div>", unsafe_allow_html=True)