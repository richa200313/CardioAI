import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

def process_pulkit_data(filepath):
    df = pd.read_excel(filepath)
    # Map Columns
    col_map = {
        'AGE': 'age',
        'Sex': 'sex',
        'OCCUPATION': 'occupation',
        'BLOOD PRESSURE higher ': 'systolic_bp',
        'blood pressure lower': 'diastolic_bp',
        'Heart Rate': 'heart_rate',
        'MEDICAL CONDITION (DM/HTN/HD)': 'med_cond',
        'FAMILY HISTORY OF HEART DISEASE': 'family_history',
        'BLOOD SUGAR': 'blood_sugar',
        'TOTAL COLESTROL': 'total_cholesterol',
        'PHYSICAL ACTIVITY': 'physical_activity',
        'SMOKING': 'smoking',
        'ALCOHOL HISTORY': 'alcohol',
        'DIET TYPE': 'diet_type',
        'STRESS LEVEL': 'stress_level'
    }
    df = df.rename(columns=col_map)
    # Keep only mapped columns that exist
    cols_to_keep = [v for v in col_map.values() if v in df.columns]
    df = df[cols_to_keep].copy()

    # Map SEX: MALE=1, Female=0
    df['sex'] = df['sex'].astype(str).str.lower().map({'male': 1, 'female': 0, '1': 1, '0': 0})
    
    # Map Family History: Yes=1, No=0
    df['family_history'] = df['family_history'].astype(str).str.lower().map({'yes': 1, 'no': 0, '1': 1, '0': 0})

    # Med Condition mapping to Diabetic, Hypertension, Diagnosed_before (HD)
    # 0=DM+, 1=HTN+, 2=HD+, 3=DM+/HTN+/HD+, 4=HTN+/HD+, 5=NO MEDICAL CONDITION, 6=HTN+/DM+, 7=HD+/DM+
    def parse_cond(val):
        try:
            val = int(float(val))
            dm = 1 if val in [0, 3, 6, 7] else 0
            htn = 1 if val in [1, 3, 4, 6] else 0
            hd = 1 if val in [2, 3, 4, 7] else 0
            return pd.Series([dm, htn, hd])
        except:
            return pd.Series([0, 0, 0])
            
    if 'med_cond' in df.columns:
        df[['diabetic', 'hypertension', 'diagnosed_before']] = df['med_cond'].apply(parse_cond)
        df = df.drop(columns=['med_cond'])

    return df

def process_cardio_data(filepath):
    df = pd.read_excel(filepath)
    col_map = {
        'Age': 'age',
        'Gender': 'sex',
        'occupation_encoded': 'occupation',
        'systolic_bp': 'systolic_bp',
        'diastolic_bp': 'diastolic_bp',
        'heart_rate': 'heart_rate',
        'diabetic_encoded': 'diabetic',
        'Hypertension': 'hypertension',
        'family_history': 'family_history',
        'blood_sugar': 'blood_sugar',
        'total_cholesterol': 'total_cholesterol',
        'physical_activity': 'physical_activity',
        'smoking_encoded': 'smoking',
        'alcohol_encoded': 'alcohol',
        'diet_type': 'diet_type',
        'Stress Level (Self-Assessment)': 'stress_level',
        'diagnosed_before': 'diagnosed_before'
    }
    df = df.rename(columns=col_map)
    cols_to_keep = [v for v in col_map.values() if v in df.columns]
    df = df[cols_to_keep].copy()

    # Map mapping string values if they exist, else assume numeric
    df['sex'] = df['sex'].astype(str).str.lower().map({'male': 1, 'female': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0})
    df['family_history'] = pd.to_numeric(df['family_history'], errors='coerce')
    df['diabetic'] = pd.to_numeric(df['diabetic'], errors='coerce')
    df['hypertension'] = pd.to_numeric(df['hypertension'], errors='coerce')
    
    return df

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base_dir, 'model')
    os.makedirs(model_dir, exist_ok=True)

    dr_pulkit_path = os.path.join(os.path.dirname(base_dir), "DR.PULKIT.xlsx")
    cardio_path = os.path.join(os.path.dirname(base_dir), "Cardivascular Data (Responses) .xlsx")

    print("Loading datasets...")
    df1 = process_pulkit_data(dr_pulkit_path)
    df2 = process_cardio_data(cardio_path)

    print(f"Dataset 1 shape: {df1.shape}")
    print(f"Dataset 2 shape: {df2.shape}")

    # Combine datasets
    df = pd.concat([df1, df2], ignore_index=True)
    
    # Fill remaining missing numeric mappings (like physical activity, diet, smoking, alcohol) just in case
    mapping_cols = ['physical_activity', 'diet_type', 'smoking', 'alcohol', 'occupation']
    for col in mapping_cols:
        if col in df.columns:
            # We assume the user mapped the words to numbers in excel or we extract first digits.
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop target unassigned explicitly if any
    df = df.dropna(subset=['diagnosed_before'])
            
    # Fill median for other nan
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.fillna(df.median(), inplace=True)

    print(f"Combined dataset shape: {df.shape}")

    X = df.drop('diagnosed_before', axis=1)
    y = df['diagnosed_before'].astype(int)

    feature_names = list(X.columns)
    joblib.dump(feature_names, os.path.join(model_dir, 'feature_names.pkl'))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Support Vector Machine": SVC(random_state=42, probability=True),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5)
    }

    report_lines = ["# Model Evaluation Report\n"]
    best_acc = 0
    best_model_name = ""
    best_model = None

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        
        report_lines.append(f"## {name}")
        report_lines.append(f"**Accuracy**: {acc * 100:.2f}%")
        report_lines.append(f"```text\n{classification_report(y_test, y_pred)}\n```\n")
        
        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model = model

    report_lines.insert(1, f"**Best Model**: {best_model_name} with {best_acc * 100:.2f}% accuracy.\n")

    with open(os.path.join(base_dir, "model_evaluation_report.md"), "w") as f:
        f.write("\n".join(report_lines))
        
    print(f"Best model selected: {best_model_name} (Accuracy: {best_acc*100:.2f}%)")
    
    # Save best model
    joblib.dump(best_model, os.path.join(model_dir, 'best_cardio_model.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    print("Report generated and best model saved successfully.")

if __name__ == "__main__":
    main()
