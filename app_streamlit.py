
import json
import pickle
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from cleantext import clean
import re

def normalize_text(text: str) -> str:
    text = clean(
        text,
        fix_unicode=True,
        to_ascii=True,
        lower=True,
        no_line_breaks=True,
        no_urls=True,
        no_emails=True,
        no_phone_numbers=True,
        lang='en',
    )
    return re.sub(r'\s+', ' ', text).strip()

MODEL_DIR = './model'
model = tf.keras.models.load_model(f'{MODEL_DIR}/best_summarizer.keras')

with open(f'{MODEL_DIR}/article_tokenizer.pkl', 'rb') as f:
    article_tokenizer = pickle.load(f)
with open(f'{MODEL_DIR}/summary_tokenizer.pkl', 'rb') as f:
    summary_tokenizer = pickle.load(f)
with open(f'{MODEL_DIR}/config.json', 'r', encoding='utf-8') as f:
    cfg = json.load(f)

ARTICLE_MAX_LEN = cfg['article_max_len']
SUMMARY_MAX_LEN = cfg['summary_max_len']
summary_start_id = summary_tokenizer.word_index.get('<start>')
summary_end_id = summary_tokenizer.word_index.get('<end>')

def generate_summary(article_text: str) -> str:
    src = article_tokenizer.texts_to_sequences([normalize_text(article_text)])
    src = pad_sequences(src, maxlen=ARTICLE_MAX_LEN, padding='post', truncating='post')

    decoded = [summary_start_id]
    for t in range(SUMMARY_MAX_LEN - 1):
        tgt = pad_sequences([decoded], maxlen=SUMMARY_MAX_LEN, padding='post', truncating='post')
        pred = model.predict([src, tgt], verbose=0)
        next_id = int(np.argmax(pred[0, t, :]))
        if next_id == 0 or (summary_end_id is not None and next_id == summary_end_id):
            break
        decoded.append(next_id)

    words = [summary_tokenizer.index_word.get(i, '') for i in decoded[1:]]
    words = [w for w in words if w not in {'', '<start>', '<end>'}]
    return ' '.join(words).strip()

st.title('English News Summarization')
st.caption('Encoder-Decoder + Attention + Pretrained Embeddings')

article = st.text_area('Paste a long English article', height=280)
if st.button('Generate Summary') and article.strip():
    summary = generate_summary(article)
    st.subheader('Generated Summary')
    st.write(summary if summary else 'No summary generated')
