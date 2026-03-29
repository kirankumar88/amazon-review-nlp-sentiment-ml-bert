import streamlit as st
import pickle
import pandas as pd
import re

# Load trained model
model = pickle.load(open("model/logistic_sentiment_model.pkl", "rb"))

st.set_page_config(page_title="Sentiment Analysis Dashboard", layout="wide")

# ---------------- Text Cleaning ----------------
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# ---------------- Sidebar ----------------
st.sidebar.title("Sentiment Analysis Dashboard")

st.sidebar.header("Selected Model")
st.sidebar.write("Logistic Regression (TF-IDF)")
st.sidebar.write("Accuracy: 0.86")
st.sidebar.write("F1 Score: 0.86")

st.sidebar.header("Model Comparison")
model_stats = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM", "Tuned Logistic", "BERT"],
    "Accuracy": [0.86, 0.85, 0.86, 0.94],
    "F1 Score": [0.86, 0.85, 0.86, 0.94]
})
st.sidebar.table(model_stats)

# ---------------- Main Page ----------------
st.title("Amazon Review Sentiment Analysis Dashboard")

# -------- Single Prediction --------
st.subheader("Single Review Prediction")

review = st.text_area("Enter Review Text")

if st.button("Predict Sentiment"):
    cleaned = clean_text(review)
    prediction = model.predict([cleaned])[0]
    
    if prediction == 1:
        st.success("Positive Review 😊")
    else:
        st.error("Negative Review 😞")

# -------- CSV Upload Section --------
st.subheader("Batch Prediction from CSV")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file, encoding="utf-8")
    except:
        data = pd.read_csv(uploaded_file, encoding="latin-1")

    st.write("Preview of Uploaded Data")
    st.dataframe(data.head())

    text_column = st.selectbox("Select column containing reviews", data.columns)

    if st.button("Run Batch Prediction"):
        data["clean_text"] = data[text_column].astype(str).apply(clean_text)
        predictions = model.predict(data["clean_text"])
        data["Sentiment"] = predictions
        data["Sentiment"] = data["Sentiment"].map({1: "Positive", 0: "Negative"})

        st.write("Prediction Results")
        st.dataframe(data)

        # Sentiment Summary
        st.subheader("Sentiment Summary")
        sentiment_counts = data["Sentiment"].value_counts()

        col1, col2 = st.columns(2)
        col1.metric("Positive Reviews", sentiment_counts.get("Positive", 0))
        col2.metric("Negative Reviews", sentiment_counts.get("Negative", 0))

        st.bar_chart(sentiment_counts)

        # Download predictions
        csv = data.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=csv,
            file_name="sentiment_predictions.csv",
            mime="text/csv"
        )