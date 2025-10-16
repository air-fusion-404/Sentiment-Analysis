import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import pandas as pd
import time

# Load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
model = AutoModelForSequenceClassification.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")

# Sentiment scoring function
def sentiment_score(text):
    tokens = tokenizer.encode(text, truncation=True, max_length=512, return_tensors='pt')

    result = model(tokens)
    return int(torch.argmax(result.logits)) + 1  # Score from 1 to 5

# Extract all visible <p> tags from any webpage using Selenium
def extract_paragraphs(url):
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")

    driver = webdriver.Chrome(options=chrome_options)
    driver.get(url)
    time.sleep(5)  # Allow JS to load

    soup = BeautifulSoup(driver.page_source, 'html.parser')
    driver.quit()

    paragraphs = [p.get_text(strip=True) for p in soup.find_all('p') if len(p.get_text(strip=True)) > 40]
    return paragraphs

# Streamlit UI
st.set_page_config(page_title=" Sentiment Analyzer(Emotion classification)", layout="centered", page_icon="🧠")
st.title("🧠 Sentiment Analyzer(Emotion classification)")
url = st.text_input("Enter a review/discussion URL (Quora, Yelp, Blogs, etc.):")

if st.button("Analyze"):
    with st.spinner("Fetching and analyzing..."):
        try:
            paragraphs = extract_paragraphs(url)
            if not paragraphs:
                st.warning("No valid reviews or text found. Try another page.")
            else:
                df = pd.DataFrame(paragraphs, columns=["Text"])
                
                # Sentiment scores
                df["Sentiment Score"] = df["Text"].apply(sentiment_score)

                # Map scores to emotions
                sentiment_labels = {
                    1: " Not Satisfying",
                    2: " Slightly Satisfying",
                    3: " Neutral",
                    4: " Satisfied",
                    5: " Very Satisfied"
                }
                df["Emotion"] = df["Sentiment Score"].map(sentiment_labels)

                st.success(f"Found {len(df)} paragraphs. Sentiment scores and emotions added.")
                st.dataframe(df)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
