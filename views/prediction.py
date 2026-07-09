import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from data_loader import load_dataset

st.title("🔍 Activity Prediction")
st.write("Predict human activity using trained Deep Learning models.")

X_train, X_test, y_train, y_test = load_dataset()

activity_labels = {
    0: "Walking", 1: "Walking Upstairs", 2: "Walking Downstairs",
    3: "Sitting", 4: "Standing", 5: "Laying"
}

model_option = st.radio("Select Model", ["LSTM", "GRU"], horizontal=True)

model_path = os.path.join(
    BASE_DIR, "models",
    "lstm_har_model.keras" if model_option == "LSTM" else "gru_har_model.keras"
)
model = load_model(model_path)

sample_index = st.number_input(
    "Choose Test Sample", min_value=0, max_value=len(X_test) - 1, value=0, step=1
)

if st.button("Predict Activity"):
    sample = np.expand_dims(X_test[sample_index], axis=0)
    prediction = model.predict(sample, verbose=0)
    predicted = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    actual = int(y_test[sample_index])

    col1, col2 = st.columns(2)
    with col1:
        st.success("Actual Activity")
        st.write(activity_labels[actual])
    with col2:
        st.info("Predicted Activity")
        st.write(activity_labels[predicted])

    st.metric("Prediction Confidence", f"{confidence:.2f}%")

    if actual == predicted:
        st.success("✅ Correct Prediction")
    else:
        st.error("❌ Incorrect Prediction")

    st.subheader("Prediction Probabilities")
    prob_df = pd.DataFrame({
        "Activity": list(activity_labels.values()),
        "Probability": prediction[0]
    })
    st.bar_chart(prob_df.set_index("Activity"))
    st.dataframe(prob_df)