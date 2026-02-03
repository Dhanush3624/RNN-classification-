import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# load the IMDB dataset word index

word_index = imdb.get_word_index()

reverse_word_index = {value : key for key,value in word_index.items()}

model = load_model('simple_rnn_imdb.h5')

# helper function
#   function for decoded review

def decode_review(encoded_review):
    return ' '.join(reverse_word_index.get(i - 3,'?') for i in encoded_review)

# function for preprocessing text

def preprocessing_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word,2)+3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen = 500)
    return padded_review

def predict_sentiment(review):
    preprocessed_input = preprocessing_text(review)
    prediction = model.predict(preprocessed_input)
    sentiment = 'positive' if prediction[0][0] > 0.5 else 'negative'
    return sentiment,prediction[0][0]


# Streamlit app
import streamlit as st

st.title('IMDB movie review sentiment analysis')
st.write('enter a movie review to classify it is positive or negtive.')
user_input = st.text_area('moview review')
if st.button('classify'):
    preprocessed_input = preprocessing_text(user_input)
    prediction = model.predict(preprocessed_input)
    sentiment  = 'positive' if prediction[0][0] > 0.5 else 'negative'

    # to disply the result
    st.write(f"sentiment:{sentiment}")
    st.write(f"prediction score:{prediction[0][0]}")

else:
    st.write('please the enter the movie')

