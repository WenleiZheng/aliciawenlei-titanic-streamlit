import sys
from pathlib import Path

import streamlit as st

# `streamlit run app/main.py` puts app/ on the path, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model import evaluate, load_data, predict, train_model  # noqa: E402

st.set_page_config(page_title="Titanic survival")
st.title("Titanic survival")


@st.cache_resource
def fitted():
    df = load_data()
    return df, train_model(df), evaluate(df)


df, model, scores = fitted()

st.subheader("Cross-validated performance")
st.table(scores)

st.subheader("Predict for one passenger")
passenger = {
    "Pclass": st.selectbox("Ticket class", [1, 2, 3], index=2),
    "Sex": st.radio("Sex", ["female", "male"], horizontal=True),
    "Age": st.slider("Age", 0, 80, 30),
    "SibSp": st.slider("Siblings or spouses aboard", 0, 8, 0),
    "Parch": st.slider("Parents or children aboard", 0, 6, 0),
    "Fare": st.slider("Fare (GBP)", 0.0, 515.0, 15.0),
}
st.metric("Predicted survival probability", f"{predict(model, passenger):.0%}")

st.subheader("Data sample")
st.dataframe(df.head())
