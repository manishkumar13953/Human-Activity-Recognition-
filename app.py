import streamlit as st

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide"
)

home = st.Page("views/home.py", title="Home", icon="🏠", default=True)
prediction = st.Page("views/prediction.py", title="Prediction", icon="🔍")
performance = st.Page("views/model_performance.py", title="Model Performance", icon="📊")
comparison = st.Page("views/model_comparison.py", title="Model Comparison", icon="📈")
about = st.Page("views/about.py", title="About Project", icon="ℹ️")

pg = st.navigation([home, prediction, performance, comparison, about])
pg.run()