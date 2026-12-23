"""E-commerce Product Classifier: Streamlit app.

Run it from this folder with:  python -m streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import preprocess

BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="E-commerce Product Classifier", page_icon="🛒", layout="centered")


@st.cache_resource
def load_model():
    """Load the trained pipeline once and reuse it for every prediction."""
    model = joblib.load(BASE_DIR / "models" / "model.pkl")
    meta = json.loads((BASE_DIR / "models" / "meta.json").read_text(encoding="utf-8"))
    return model, meta


model, meta = load_model()

EXAMPLES = {
    "Write my own text": "",
    "Example: kitchen item": "Non-stick frying pan 24 cm with glass lid, suitable for gas stove and induction cooktop",
    "Example: book": "The complete guide to personal finance and investing for beginners, paperback edition",
    "Example: clothing": "Women's cotton printed kurti with three quarter sleeves, round neck, size medium",
    "Example: gadget": "Portable bluetooth speaker with deep bass, built-in microphone and 12 hour battery",
}

st.title("🛒 E-commerce Product Classifier")
st.write("Type a product title or description. The model predicts which of these categories it belongs to: "
         + ", ".join(meta["classes"]) + ".")

with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {meta['model_name']}")
    st.metric("Test accuracy", f"{meta['accuracy']:.1%}")
    st.metric("Macro F1 score", f"{meta['f1_macro']:.1%}")
    st.write(f"**Trained on:** {meta['train_rows']:,} products")
    st.write(f"**Tested on:** {meta['test_rows']:,} products")
    st.caption("NLP Lab Final. Text is cleaned with NLTK, turned into TF-IDF features "
               "and classified with scikit-learn.")

choice = st.selectbox("Try an example (optional)", list(EXAMPLES))
user_text = st.text_area(
    "Product title or description",
    value=EXAMPLES[choice],
    height=150,
    key=f"text_{choice}",
    placeholder="For example: Wireless mouse with USB receiver and 2 year battery life",
)

if st.button("Predict category", type="primary"):
    cleaned = preprocess(user_text)
    if not user_text.strip():
        st.warning("Please type some text first.")
    elif not cleaned:
        st.warning("No useful words were left after cleaning. Please write a longer description in English.")
    else:
        probabilities = model.predict_proba([cleaned])[0]
        result = pd.DataFrame({"Category": model.classes_, "Confidence": probabilities})
        result = result.sort_values("Confidence", ascending=False).reset_index(drop=True)
        top = result.iloc[0]

        st.success(f"Predicted category: **{top['Category']}**")
        st.metric("Confidence", f"{top['Confidence']:.1%}")
        if top["Confidence"] < 0.5:
            st.info("The model is not very sure about this one. Adding more detail usually helps.")

        st.subheader("Confidence for each category")
        st.bar_chart(result.set_index("Category")["Confidence"], horizontal=True)
        st.dataframe(result.style.format({"Confidence": "{:.1%}"}), hide_index=True, width="stretch")

        with st.expander("See the text after preprocessing"):
            st.write(cleaned)
