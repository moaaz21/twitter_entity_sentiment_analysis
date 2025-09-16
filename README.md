# Twitter Entity Sentiment Analysis

A project to analyze sentiment in tweets using:
- TF-IDF + Logistic Regression (baseline)
- LSTM
- Transformer models (BERT/RoBERTa)

## Dataset
Download from Kaggle: [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)

```bash
kaggle datasets download -d jp797498e/twitter-entity-sentiment-analysis
unzip twitter-entity-sentiment-analysis.zip -d data/
```

## Setup
```bash
pip install -r requirements.txt
```

## Training
Run the notebook script:
```bash
python notebook.py
```

## Inference (Streamlit App)
```bash
streamlit run streamlit_app.py
```

## Repo Structure
```
.
├── data/                  # dataset (not included)
├── notebook.py            # training notebook script
├── streamlit_app.py       # web app for inference
├── requirements.txt       # dependencies
├── README.md              # project documentation
├── .gitignore             # ignored files
```

## Notes
- Models are saved as artifacts after training.
- Streamlit app supports TF-IDF, LSTM, and Transformers.
