import streamlit as st
import numpy as np
import pickle
import pandas as pd
from fuzzywuzzy import process

# Load model
with open("model/disease_model.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
symptoms_dict = bundle["symptoms_dict"]
diseases_dict = bundle["diseases_dict"]

# Load extra datasets
description = pd.read_csv("dataset/description.csv")
precautions = pd.read_csv("dataset/precautions_df.csv")
medications = pd.read_csv("dataset/medications.csv")
diets = pd.read_csv("dataset/diets.csv")
workout = pd.read_csv("dataset/workout_df.csv")

# Functions
def correct_spelling(symptom):
    match, score = process.extractOne(symptom, symptoms_dict.keys())
    return match if score >= 80 else None

def predict_disease(symptom_list):
    input_vector = np.zeros(len(symptoms_dict))
    for s in symptom_list:
        input_vector[symptoms_dict[s]] = 1
    prediction = model.predict([input_vector])[0]
    return diseases_dict[prediction]

def get_info(disease):
    desc = description[description.Disease == disease]["Description"].values
    prec = precautions[precautions.Disease == disease].iloc[:, 1:].values
    meds = medications[medications.Disease == disease]["Medication"].values
    diet = diets[diets.Disease == disease]["Diet"].values
    work = workout[workout.disease == disease]["workout"].values
    return desc, prec, meds, diet, work

# UI
st.set_page_config(page_title="Disease Prediction System")

st.title("🩺 Disease Prediction System")
st.write("Enter symptoms separated by commas")

user_input = st.text_input(
    "Example: headache, fever, vomiting"
)

if st.button("Predict"):
    if not user_input.strip():
        st.warning("Please enter symptoms")
    else:
        raw_symptoms = [s.strip().lower() for s in user_input.split(",")]
        corrected = []

        for s in raw_symptoms:
            cs = correct_spelling(s)
            if cs:
                corrected.append(cs)

        if not corrected:
            st.error("No valid symptoms found")
        else:
            disease = predict_disease(corrected)
            desc, prec, meds, diet, work = get_info(disease)

            st.success(f"✅ Predicted Disease: **{disease}**")

            st.subheader("📝 Description")
            st.write(desc[0])

            st.subheader("⚠️ Precautions")
            for p in prec[0]:
                st.write("-", p)

            st.subheader("💊 Medications")
            for m in meds:
                st.write("-", m)

            st.subheader("🥗 Diet")
            for d in diet:
                st.write("-", d)

            st.subheader("🏃 Workout")
            for w in work:
                st.write("-", w)
