# Twitter Entity Sentiment Analysis
# Notebook-style Python script for Jupyter or standalone execution.

################################################################################
# 0. Notes / Prerequisites
################################################################################
# 1) Download dataset from Kaggle:
#      kaggle datasets download -d jp797498e/twitter-entity-sentiment-analysis
#      unzip twitter-entity-sentiment-analysis.zip -d data/
# 2) Create a Python environment and install requirements.txt
# 3) This notebook contains:
#    - TF-IDF + Logistic Regression baseline
#    - LSTM model
#    - Transformer-based (BERT/RoBERTa) fine-tuning
# 4) Streamlit app for inference is in streamlit_app.py

################################################################################
# 1. Imports
################################################################################
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset, load_metric
import joblib
import pickle

################################################################################
# 2. Load dataset
################################################################################
DATA_PATH = "data/"
csv_files = [os.path.join(DATA_PATH, f) for f in os.listdir(DATA_PATH) if f.lower().endswith('.csv')]
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {DATA_PATH}. Please download dataset.")
print("Found CSV files:", csv_files)

df = pd.read_csv(csv_files[0])

################################################################################
# 3. Quick exploration & cleaning
################################################################################
TEXT_COL_CANDIDATES = ['text', 'tweet', 'content', 'sentence']
SENT_COL_CANDIDATES = ['sentiment', 'label', 'entity_sentiment']
text_col = next((c for c in TEXT_COL_CANDIDATES if c in df.columns), None)
sent_col = next((c for c in SENT_COL_CANDIDATES if c in df.columns), None)
if text_col is None or sent_col is None:
    raise ValueError("Please set text_col and sent_col manually.")
df = df[[text_col, sent_col]].dropna()

################################################################################
# 4. Encode labels
################################################################################
le = LabelEncoder()
df['label'] = le.fit_transform(df[sent_col])
train_df, test_df = train_test_split(df, test_size=0.15, stratify=df['label'], random_state=42)
train_df, val_df = train_test_split(train_df, test_size=0.15, stratify=train_df['label'], random_state=42)

################################################################################
# 5. TF-IDF + Logistic Regression
################################################################################
pipeline = Pipeline([('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')),
                     ('clf', LogisticRegression(max_iter=1000))])
pipeline.fit(train_df[text_col], train_df['label'])
preds = pipeline.predict(val_df[text_col])
print('TF-IDF + LR Accuracy:', accuracy_score(val_df['label'], preds))
print(classification_report(val_df['label'], preds, target_names=le.classes_))

################################################################################
# 6. LSTM Model
################################################################################
MAX_VOCAB, MAX_LEN = 20000, 128
tokenizer_keras = Tokenizer(num_words=MAX_VOCAB, oov_token='<OOV>')
tokenizer_keras.fit_on_texts(train_df[text_col])
X_train = pad_sequences(tokenizer_keras.texts_to_sequences(train_df[text_col]), maxlen=MAX_LEN)
X_val = pad_sequences(tokenizer_keras.texts_to_sequences(val_df[text_col]), maxlen=MAX_LEN)
y_train = tf.keras.utils.to_categorical(train_df['label'])
y_val = tf.keras.utils.to_categorical(val_df['label'])

model = Sequential([
    Embedding(input_dim=MAX_VOCAB, output_dim=128, input_length=MAX_LEN),
    Bidirectional(LSTM(128)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(y_train.shape[1], activation='softmax')
])
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=3, batch_size=64)

################################################################################
# 7. Transformer Model
################################################################################
MODEL_NAME = 'distilroberta-base'
hf_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
def hf_tokenize(batch): return hf_tokenizer(batch['text'], truncation=True, padding='max_length', max_length=128)
hf_train = Dataset.from_pandas(train_df.rename(columns={text_col: 'text'})).map(lambda x: {'label': x['label']})
hf_val = Dataset.from_pandas(val_df.rename(columns={text_col: 'text'})).map(lambda x: {'label': x['label']})
hf_train = hf_train.map(hf_tokenize, batched=True)
hf_val = hf_val.map(hf_tokenize, batched=True)
hf_train.set_format(type='torch', columns=['input_ids','attention_mask','label'])
hf_val.set_format(type='torch', columns=['input_ids','attention_mask','label'])
model_hf = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(le.classes_))
training_args = TrainingArguments(output_dir='./hf_checkpoints', num_train_epochs=2,
                                  per_device_train_batch_size=16, evaluation_strategy='epoch',
                                  save_strategy='epoch', load_best_model_at_end=True, metric_for_best_model='accuracy')
accuracy = load_metric('accuracy')
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=preds, references=labels)
trainer = Trainer(model=model_hf, args=training_args, train_dataset=hf_train, eval_dataset=hf_val,
                  compute_metrics=compute_metrics)
trainer.train()

################################################################################
# 8. Save Artifacts
################################################################################
joblib.dump(pipeline, 'tfidf_lr_pipeline.joblib')
model.save('lstm_model.h5')
with open('tokenizer_keras.pkl', 'wb') as f: pickle.dump(tokenizer_keras, f)
model_hf.save_pretrained('hf_model')
hf_tokenizer.save_pretrained('hf_model')
print("Models saved successfully.")
