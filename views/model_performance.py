import os
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results_dir = os.path.join(BASE_DIR, "results")

st.title("📊 Model Performance")

col1, col2 = st.columns(2)
with col1:
    st.image(os.path.join(results_dir, "accuracy_plot.png"), caption="Accuracy")
with col2:
    st.image(os.path.join(results_dir, "loss_plot.png"), caption="Loss")

st.image(os.path.join(results_dir, "confusion_matrix_heatmap.png"), caption="Confusion Matrix")

report_path = os.path.join(results_dir, "classification_report.txt")
if os.path.exists(report_path):
    st.subheader("Classification Report")
    with open(report_path) as f:
        st.text(f.read())