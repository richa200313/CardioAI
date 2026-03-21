import joblib
import os
import numpy as np
import pandas as pd

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(base_dir, 'model', 'best_cardio_model.pkl')
scaler_path = os.path.join(base_dir, 'model', 'scaler.pkl')
features_path = os.path.join(base_dir, 'model', 'feature_names.pkl')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)
except Exception as e:
    model = None
    scaler = None
    feature_names = None

def predict_risk(patient_data_dict):
    if model is None or scaler is None or feature_names is None:
        raise ValueError("Model, Scaler, or Feature Names are not loaded.")
    
    # Create DataFrame with a single row, strictly ordering columns
    df = pd.DataFrame([patient_data_dict], columns=feature_names)
    
    # Scale features
    features_scaled = scaler.transform(df)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0] # [prob_class_0, prob_class_1]
    
    return prediction, probabilities
