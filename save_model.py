import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load dataset
dataset = pd.read_csv('dataset/Training.csv')

X = dataset.drop('prognosis', axis=1)
y = dataset['prognosis']

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=20
)

# Train model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Symptoms & diseases dictionaries (shortened here – use FULL dict)
symptoms_list_processed = {symptom.replace('_', ' ').lower(): value for symptom, value in {
    'itching': 0, 'skin_rash': 1, 'nodal_skin_eruptions': 2
}.items()}

diseases_list = {
    15: 'Fungal infection',
    4: 'Allergy'
}

# Save everything together
model_bundle = {
    "model": rf,
    "label_encoder": le,
    "symptoms_dict": symptoms_list_processed,
    "diseases_dict": diseases_list
}

with open("model/disease_model.pkl", "wb") as f:
    pickle.dump(model_bundle, f)

print("Model saved successfully")
