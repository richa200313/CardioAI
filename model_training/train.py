import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import re

def clean_sleep(val):
    if pd.isna(val): return 7.0
    if isinstance(val, (int, float)): return float(val)
    val = str(val).lower()
    if 'less than 5' in val: return 4.0
    if '5' in val and '6' in val: return 5.5
    if '6' in val and '7' in val: return 6.5
    if '7' in val and '8' in val: return 7.5
    if '8' in val and '9' in val: return 8.5
    if '9' in val and '10' in val: return 9.5
    if 'more than' in val: return 10.0
    nums = re.findall(r'\d+\.?\d*', val)
    if nums: return float(nums[0])
    return 7.0

def clean_cigarettes(val):
    if pd.isna(val): return 0.0
    if isinstance(val, (int, float)): return float(val)
    val = str(val).lower()
    if '1-2' in val: return 1.5
    if '2-3' in val: return 2.5
    if '5-10' in val: return 7.5
    if '10-20' in val: return 15.0
    nums = re.findall(r'\d+\.?\d*', val)
    if nums: return float(nums[0])
    return 0.0

def clean_weight(val):
    if pd.isna(val): return 70.0
    if isinstance(val, (int, float)): return float(val)
    nums = re.findall(r'\d+\.?\d*', str(val))
    if nums: return float(nums[0])
    return 70.0

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    model_dir = os.path.join(base_dir, 'model')
    
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    file_path = os.path.join(os.path.dirname(base_dir), "Cardivascular Data (Responses) .xlsx")
    
    print("Loading custom dataset...")
    df = pd.read_excel(file_path)

    # Clean data
    df = df.drop(columns=['Email Address', 'Name', 'Gender'], errors='ignore')
    
    df['Average Sleep Duration'] = df['Average Sleep Duration'].apply(clean_sleep)
    df['If smoker, cigarettes per day'] = df['If smoker, cigarettes per day'].apply(clean_cigarettes)
    df['Weight_kg'] = df['Weight_kg'].apply(clean_weight)
    
    # Ensure all columns are numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    df = df.fillna(df.median())

    # Target
    target_col = 'diagnosed_before'
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Save feature names
    feature_names = list(X.columns)
    joblib.dump(feature_names, os.path.join(model_dir, 'feature_names.pkl'))
    print("Features:", feature_names)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training Random Forest Classifier on new dataset...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    model_path = os.path.join(model_dir, 'random_forest_model.pkl')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print("Model, scaler, and feature names saved.")

if __name__ == "__main__":
    main()
