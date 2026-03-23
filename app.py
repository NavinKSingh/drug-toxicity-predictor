import streamlit as st
import deepchem as dc
from rdkit import Chem
import joblib
import numpy as np

st.set_page_config(page_title="Drug Toxicity Predictor")

st.title("Drug Toxicity Predictor")

model = joblib.load("tox21_model.pkl")

tasks, _, _ = dc.molnet.load_tox21()

with st.form("input_form", clear_on_submit=True):

    smiles_input = st.text_input(
        "Enter SMILES string",
        placeholder="e.g., CCO"
    )

    col1, col2 = st.columns(2)

    with col1:
        submit = st.form_submit_button("Predict")

    with col2:
        clear = st.form_submit_button("Clear")

if submit and smiles_input:

    mol = Chem.MolFromSmiles(smiles_input)

    if mol is None:
        st.error("Invalid SMILES")
    else:
        try:
            featurizer = dc.feat.CircularFingerprint(size=1024)
            X = featurizer.featurize([smiles_input])

            preds = model.predict_proba(X)

            final_preds = []
            for i in range(len(tasks)):
                final_preds.append(preds[i][0][1])

            toxic_count = sum(1 for p in final_preds if p > 0.5)

            st.subheader("Summary")
            st.write(f"Toxic alerts: {toxic_count} / {len(tasks)} endpoints")

            st.subheader("Detailed Toxicity Predictions")

            for i, task in enumerate(tasks):
                prob = final_preds[i]
                label = "Toxic" if prob > 0.5 else "Non-Toxic"
                st.write(f"{task}: {prob:.3f} → {label}")

        except Exception as e:
            st.error(f"Error: {str(e)}")