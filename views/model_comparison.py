import os
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from data_loader import load_dataset

st.title("📈 LSTM vs GRU Comparison")

X_train, X_test, y_train, y_test = load_dataset()

models = {
    "LSTM": os.path.join(BASE_DIR, "models", "lstm_har_model.keras"),
    "GRU": os.path.join(BASE_DIR, "models", "gru_har_model.keras"),
}

rows = []
for name, path in models.items():
    model = load_model(path)
    start = time.time()
    pred = model.predict(X_test, verbose=0)
    elapsed = time.time() - start
    pred = np.argmax(pred, axis=1)
    acc = accuracy_score(y_test, pred)
    rows.append({"Model": name, "Accuracy": round(acc, 4), "Inference Time (s)": round(elapsed, 2)})

df = pd.DataFrame(rows)
st.dataframe(df)
st.bar_chart(df.set_index("Model")["Accuracy"])