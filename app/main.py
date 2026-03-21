import streamlit as st
import inference

st.set_page_config(page_title="Cardiovascular Risk Predictor", page_icon="🫀", layout="wide")

st.title("🫀 Comprehensive Cardiovascular Risk Analysis")
st.write("Enter the patient's lifestyle and vitals based on the custom cardiovascular dataset questionnaire.")

with st.form("patient_form"):
    st.subheader("Patient Vitals and Lifestyle Profile")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Demographics & Vitals**")
        age = st.number_input("Age", min_value=1, max_value=120, value=45)
        height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0)
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)
        gender2 = st.selectbox("Gender", options=[(1, "Male"), (0, "Female")], format_func=lambda x: x[1])[0]
        occupation = st.selectbox("Occupation", options=[(0, "Student"), (1, "Professional"), (2, "Other")], format_func=lambda x: x[1])[0]
        
        st.markdown("**Blood Pressure & Heart Rate**")
        systolic_bp = st.number_input("Systolic BP (mm Hg)", min_value=50, max_value=250, value=120)
        diastolic_bp = st.number_input("Diastolic BP (mm Hg)", min_value=40, max_value=150, value=80)
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=200, value=72)
        
    with col2:
        st.markdown("**Lifestyle & Habits**")
        sleep = st.number_input("Average Sleep Duration (hours)", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
        stress = st.slider("Stress Level (1-10)", min_value=1, max_value=10, value=5)
        physical_activity = st.selectbox("Physical Activity Level", options=[(0, "None"), (1, "Low"), (2, "Moderate"), (3, "High")], format_func=lambda x: x[1])[0]
        steps = st.number_input("Steps in a day", min_value=0, max_value=50000, value=5000)
        diet_type = st.selectbox("Diet Type", options=[(0, "Vegetarian"), (1, "Non-Vegetarian"), (2, "Vegan")], format_func=lambda x: x[1])[0]
        
        alcohol = st.selectbox("Alcohol Consumption", options=[(0, "None"), (1, "Occasional"), (2, "Regular")], format_func=lambda x: x[1])[0]
        smoking = st.selectbox("Smoking Status", options=[(0, "Non-Smoker"), (1, "Former Smoker"), (2, "Current Smoker")], format_func=lambda x: x[1])[0]
        cigarettes = st.number_input("If smoker, cigarettes per day (0 if none)", min_value=0.0, max_value=100.0, value=0.0)

    with col3:
        st.markdown("**Medical History**")
        hypertension = st.selectbox("Hypertension", options=[(0, "No"), (1, "Yes")], format_func=lambda x: x[1])[0]
        diabetic = st.selectbox("Diabetic", options=[(0, "No"), (1, "Yes")], format_func=lambda x: x[1])[0]
        family_history = st.selectbox("Family History of Heart Disease", options=[(0, "No"), (1, "Yes")], format_func=lambda x: x[1])[0]
        
        st.markdown("**Blood Work**")
        cholesterol = st.number_input("Total Cholesterol", min_value=50.0, max_value=600.0, value=180.0)
        blood_sugar = st.number_input("Blood Sugar", min_value=50, max_value=400, value=90)

    submit = st.form_submit_button("Analyze Risk Profile", type="primary")

if submit:
    patient_data = {
        'age': age,
        'sex': gender2,
        'occupation': occupation,
        'systolic_bp': systolic_bp,
        'diastolic_bp': diastolic_bp,
        'heart_rate': heart_rate,
        'diabetic': diabetic,
        'hypertension': hypertension,
        'family_history': family_history,
        'blood_sugar': blood_sugar,
        'total_cholesterol': float(cholesterol),
        'physical_activity': physical_activity,
        'smoking': smoking,
        'alcohol': alcohol,
        'diet_type': diet_type,
        'stress_level': stress
    }
    
    with st.spinner("Analyzing patient profile with ML model..."):
        try:
            prediction, probabilities = inference.predict_risk(patient_data)
            
            st.markdown("---")
            st.subheader("Prediction Results")
            risk_percentage = probabilities[1] * 100
            
            if prediction == 1:
                st.error(f"### ⚠️ Elevated Risk Detected")
                st.write(f"**Calculated Probability:** {risk_percentage:.1f}%")
                st.write("The model identified patterns consistent with cardiovascular conditions based on the custom dataset. Suggest comprehensive clinical evaluation.")
            else:
                st.success(f"### ✅ Low Risk Detected")
                st.write(f"**Calculated Probability:** {risk_percentage:.1f}%")
                st.write("The model does not detect immediate patterns of cardiovascular risk. Maintain a healthy lifestyle!")
                
            st.progress(float(probabilities[1]))
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")
