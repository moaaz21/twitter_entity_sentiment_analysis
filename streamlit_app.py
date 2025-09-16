import streamlit as st
import joblib
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.title('Sentiment Analyzer — TF-IDF, LSTM & Transformer')
model_choice = st.selectbox('Choose model', ['TF-IDF + LR (fast)', 'LSTM (local)', 'Transformer (HF)'])
user_text = st.text_area('Enter text to analyze', height=150)

if st.button('Predict'):
    if not user_text.strip():
        st.warning('Please write some text first')
    else:
        if model_choice == 'TF-IDF + LR (fast)':
            pipe = joblib.load('tfidf_lr_pipeline.joblib')
            pred = pipe.predict([user_text])[0]
            st.write('Prediction:', pred)
        elif model_choice == 'LSTM (local)':
            with open('tokenizer_keras.pkl', 'rb') as f:
                tok = pickle.load(f)
            model = tf.keras.models.load_model('lstm_model.h5')
            seq = tok.texts_to_sequences([user_text])
            seq = pad_sequences(seq, maxlen=128, padding='post')
            preds = model.predict(seq)[0]
            st.write('Prediction:', np.argmax(preds))
        else:
            tokenizer = AutoTokenizer.from_pretrained('hf_model')
            model = AutoModelForSequenceClassification.from_pretrained('hf_model')
            inputs = tokenizer(user_text, return_tensors='pt', truncation=True, padding=True)
            outputs = model(**inputs)
            pred = np.argmax(outputs.logits.detach().numpy(), axis=-1)[0]
            st.write('Prediction:', pred)
