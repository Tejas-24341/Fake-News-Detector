import streamlit as st
import joblib

# Load the saved model and vectorizer
model = joblib.load('fake_news_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

def clean_text(text):
    # Basic cleaning - you can add more preprocessing here if needed
    return text.lower()

def predict_fake_news(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])  # convert text to vector form
    prediction = model.predict(text_vec)
    return "Fake News" if prediction[0] == 0 else "True News"

# Streamlit user interface
st.title("Fake News Detector")
st.write("Enter a news article or statement below:")

user_input = st.text_area("News Text")  # Text area for user input

if st.button("Predict"):
    if user_input.strip() == "":
        st.write("Please enter some text to classify.")
    else:
        result = predict_fake_news(user_input)
        st.write(f"Prediction: **{result}**")
