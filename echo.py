import streamlit as st
import pickle
import pandas as pd
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords 

# --- 1. SETUP: Load Model and Preprocessing Components ---

# Redefine the components needed for preprocessing (must match the training script)
try:
    # Ensure NLTK resources are available for the deployment environment
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
except Exception as e:
    st.error(f"NLTK setup failed. Please ensure NLTK resources (stopwords, wordnet) are downloaded in this environment. Error: {e}")
    st.stop()


def preprocess_text_for_deployment(text):
    """
    Applies the exact same text cleaning and normalization steps as in the training phase.
    """
    if pd.isna(text):
        return ""
    text = text.lower()
    # Removing special characters and punctuation
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    
    # Stopword removal and Lemmatization
    processed_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return ' '.join(processed_words)

# Load the saved model and vectorizer
try:
    with open('sentiment_model.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        loaded_vectorizer = pickle.load(f)
    st.sidebar.success("Model and Vectorizer Loaded Successfully!")
except FileNotFoundError:
    st.error("Error: Model or Vectorizer files not found. Please run your Jupyter Notebook/training script first to generate 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl'.")
    st.stop()

# --- 2. STREAMLIT APP INTERFACE ---

st.set_page_config(page_title="AI Echo Sentiment Predictor", layout="centered")

st.markdown("""
    <style>
    .st-emotion-cache-h4xjwg {
        background-color: #f0f2f6; /* Custom background for the main content area */
        border-radius: 10px;
        padding: 20px;
    }
    .main-title {
        text-align: center;
        font-size: 2.5em;
        color: #1a73e8;
        font-weight: 700;
        padding-bottom: 10px;
    }
    .subheader {
        text-align: center;
        color: #5f6368;
        padding-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🤖 AI Echo: Review Sentiment Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subheader">Analyze ChatGPT user reviews in real-time using the trained Logistic Regression model.</p>', unsafe_allow_html=True)

st.header("1. Live Sentiment Prediction")
st.write("Enter a user review below and click 'Analyze' to classify it.")

# Text Area for user input
user_review = st.text_area("User Review Text:", height=180, placeholder="E.g., The new UI update is amazing, very fast and intuitive!")

if st.button('Analyze Sentiment', help="Click to classify the text into Positive, Neutral, or Negative"):
    if user_review:
        with st.spinner('Analyzing sentiment...'):
            # 1. Preprocess the input
            cleaned_input = preprocess_text_for_deployment(user_review)

            # 2. Convert to TF-IDF features
            input_vector = loaded_vectorizer.transform([cleaned_input])

            # 3. Predict sentiment
            prediction = loaded_model.predict(input_vector)
            sentiment = prediction[0]

            # 4. Display Result with appropriate style
            st.subheader("Analysis Result:")
            
            if sentiment == 'Positive':
                st.success(f"Result: **{sentiment}** 🎉 Highly Satisfied Customer")
                st.balloons()
            elif sentiment == 'Negative':
                st.error(f"Result: **{sentiment}** 🚨 Urgent Attention Required")
            else:
                st.warning(f"Result: **{sentiment}** 🧐 Needs Monitoring")

            st.markdown("---")
            st.caption(f"Cleaned Text Used for Prediction: *{cleaned_input}*")

    else:
        st.warning("Please enter some text to analyze.")

st.markdown("---")

st.header("2. Project Technical Details")
st.info("""
    **Model Used:** Logistic Regression (Multinomial)\n
    **Feature Extraction:** TF-IDF Vectorization\n
    **Preprocessing:** Stopword Removal, Lemmatization, Lowercasing\n
    This deployment demonstrates the final deliverable of the sentiment analysis pipeline.
""")