# Amazon Review Sentiment Analysis Dashboard

This project is an end-to-end Natural Language Processing (NLP) and Machine Learning application that performs sentiment analysis on Amazon product reviews. The application allows users to predict sentiment for individual reviews or upload a CSV file for batch sentiment prediction using a Streamlit web application.

------------------------------------------------------------

PROJECT OVERVIEW

The objective of this project is to build a complete NLP pipeline for sentiment classification, including text preprocessing, feature engineering, machine learning model development, deep learning model comparison, and deployment as a web application.

The system classifies reviews into Positive or Negative sentiment.

------------------------------------------------------------

MACHINE LEARNING WORKFLOW

The project follows a complete machine learning lifecycle:

Data Collection
→ Text Cleaning and Preprocessing
→ Exploratory Data Analysis (EDA)
→ Word Cloud Visualization
→ TF-IDF Feature Extraction
→ Logistic Regression Model
→ Support Vector Machine (SVM)
→ Hyperparameter Tuning (GridSearchCV)
→ BERT Deep Learning Model
→ Model Comparison
→ Streamlit Web App Deployment

------------------------------------------------------------

MODELS USED AND PERFORMANCE

Model                      Accuracy    F1 Score
------------------------------------------------
Logistic Regression        0.86        0.86
Support Vector Machine     0.85        0.85
Tuned Logistic Regression  0.86        0.86
BERT                       0.94        0.94

Final Deployment Model: Logistic Regression (TF-IDF)

Logistic Regression was selected for deployment because it provides fast inference, low computational cost, and easy scalability for real-time applications, while BERT was used for performance comparison.

------------------------------------------------------------

STREAMLIT APPLICATION FEATURES

The deployed Streamlit dashboard includes:

- Single review sentiment prediction
- Batch prediction using CSV upload
- Automatic text column selection
- Sentiment summary (Positive vs Negative counts)
- Sentiment distribution visualization
- Download predictions as CSV
- Model comparison information in sidebar
- Interactive dashboard interface

Link : https://amazon-review-nlp-sentiment-ml-bert-a3mnemhfvcubkp9wpgy2qi.streamlit.app/
------------------------------------------------------------

PROJECT STRUCTURE

Deployment/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── data.csv
│   └── test.csv
│
├── figures/
│   ├── Amazon_reviews_world_cloud.png
│   ├── App_screenshot_1.jpg
│   └── App_screenshot_2.jpg
│
├── model/
│   └── logistic_sentiment_model.pkl
│
└── notebook/
    └── Amazon_review_NLP.ipynb

------------------------------------------------------------

HOW TO RUN THE PROJECT LOCALLY

1. Clone the repository:
   git clone https://github.com/yourusername/sentiment-analysis.git

2. Navigate to the project folder:
   cd Deployment

3. Install required packages:
   pip install -r requirements.txt

4. Run the Streamlit application:
   streamlit run app.py

------------------------------------------------------------

DATASET

The dataset consists of Amazon product reviews used for sentiment classification. The text data was cleaned, tokenized, and transformed using TF-IDF vectorization before training machine learning models.

------------------------------------------------------------

TECHNOLOGIES USED

- Python
- Pandas
- NumPy
- Scikit-learn
- Natural Language Processing (TF-IDF)
- BERT (Transformers)
- Streamlit
- Matplotlib / Seaborn
- WordCloud
- GitHub

------------------------------------------------------------

CONCLUSION

This project demonstrates a complete end-to-end machine learning pipeline from data preprocessing and feature engineering to model development, hyperparameter tuning, deep learning model comparison, and deployment as an interactive web application. Logistic Regression was selected as the deployment model due to its efficiency and scalability, while BERT achieved the highest accuracy for sentiment classification.

------------------------------------------------------------

AUTHOR

Kiran Kumar
