import streamlit as st
from transformers import pipeline
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Smart Text Summarizer", layout="centered")
st.title("🧠 Smart Text Summarizer")
st.write("Summarize long articles, essays, or reports using FLAN-T5!")

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    summarizer = pipeline(
        "summarization",
        model="google/flan-t5-small",
        tokenizer="google/flan-t5-small"
    )
    return summarizer

summarizer = load_model()

# -------------------- FUNCTIONS --------------------
def chunk_text(text, max_words=500):
    """Split large text into chunks of max_words."""
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])

def summarize_large_text(text, summarizer):
    """Summarize long text by chunking and combining."""
    chunks = list(chunk_text(text))
    summaries = []
    for chunk in chunks:
        summary = summarizer(chunk, max_length=120, min_length=30, do_sample=False)[0]['summary_text']
        summaries.append(summary)
    # Combine summaries into one final summary
    final_summary = summarizer(" ".join(summaries), max_length=150, min_length=40, do_sample=False)[0]['summary_text']
    return final_summary

def extract_text_from_file(uploaded_file):
    """Extract text from .txt or .pdf files."""
    if uploaded_file.name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8")
    elif uploaded_file.name.endswith(".pdf"):
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        return " ".join([page.extract_text() for page in pdf_reader.pages])
    return ""

def extract_key_points(text, max_points=5):
    """Extract concise key points from the text using TF-IDF scoring."""
    sentences = [s.strip() for s in text.split('.') if s.strip()]
    if len(sentences) <= max_points:
        return sentences
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(sentences)
    text_vector = vectorizer.transform([' '.join(sentences)])
    scores = cosine_similarity(X, text_vector).flatten()
    top_indices = np.argsort(scores)[-max_points:][::-1]
    key_points = [sentences[i] for i in top_indices]
    return key_points

# -------------------- USER INPUT --------------------
st.subheader("✍️ Enter Text or Upload File:")
user_input = st.text_area("Paste your text here:", height=200)
uploaded_file = st.file_uploader("Or upload a .txt / .pdf file", type=["txt", "pdf"])

if uploaded_file is not None:
    user_input = extract_text_from_file(uploaded_file)

# -------------------- SUMMARIZATION --------------------
if st.button("🔍 Generate Summary"):
    if not user_input.strip():
        st.warning("Please enter text or upload a file before summarizing.")
    else:
        with st.spinner("Summarizing... Please wait."):
            summary = summarize_large_text(user_input, summarizer)
        
        st.success("✅ Summary Generated:")
        st.write(summary)
        
        # -------------------- KEY POINTS --------------------
        st.subheader("📌 Key Points:")
        key_points = extract_key_points(summary, max_points=5)
        for point in key_points:
            st.markdown(f"- {point.strip()}.")

st.caption("Model: google/flan-t5-small | Built with ❤️ using Hugging Face + Streamlit")
