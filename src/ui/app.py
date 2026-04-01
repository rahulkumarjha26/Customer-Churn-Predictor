import streamlit as st
import requests
import pandas as pd
import json

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="🔮", layout="wide")

st.title("🔮 Customer Churn Predictor")

tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])

with tab1:
    st.header("Single Customer Prediction")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0)
            
        with col2:
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            
        with col3:
            support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", 
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            
        submit_button = st.form_submit_button("Predict Churn")
        
    if submit_button:
        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }
        
        with st.spinner("Analyzing customer risk..."):
            try:
                response = requests.post(f"{API_URL}/predict", json=customer_data)
                if response.status_code == 200:
                    result = response.json()
                    
                    st.divider()
                    st.subheader("Prediction Results")
                    
                    res_col1, res_col2 = st.columns(2)
                    
                    with res_col1:
                        # Risk Badge
                        color = "red" if result["risk_level"] == "High" else "orange" if result["risk_level"] == "Medium" else "green"
                        st.markdown(f"**Risk Level:** <span style='color:{color}; font-size: 24px;'>{result['risk_level']}</span>", unsafe_allow_html=True)
                        st.write(f"**Prediction:** {result['prediction']}")
                        st.write(f"**Confidence:** {result['confidence']:.2%}")
                        
                        # Progress bar for probability
                        st.progress(result["churn_probability"])
                        st.write(f"Churn Probability: {result['churn_probability']:.1%}")
                        
                    with res_col2:
                        st.write("**Top Risk Factors:**")
                        for factor in result["top_risk_factors"]:
                            st.write(f"- ⚠️ {factor}")
                            
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the ML API. Please make sure the API is running at localhost:8000")
                
with tab2:
    st.header("Batch Customer Prediction")
    st.write("Upload a CSV file containing customer data with the same columns as required.")
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(df.head())
        
        if st.button("Run Batch Prediction"):
            with st.spinner("Processing batch..."):
                try:
                    # Convert dataframe to list of dicts string formatted properly
                    # Be sure to handle potential nulls
                    df_clean = df.fillna("")
                    records = df_clean.to_dict(orient="records")
                    
                    response = requests.post(f"{API_URL}/predict/batch", json=records)
                    
                    if response.status_code == 200:
                        results = response.json()["results"]
                        
                        # Add results to dataframe
                        df["Prediction"] = [r["prediction"] for r in results]
                        df["Probability"] = [r["churn_probability"] for r in results]
                        df["RiskLevel"] = [r["risk_level"] for r in results]
                        
                        st.success(f"Processed {len(df)} records successfully!")
                        
                        # Analytics
                        col1, col2 = st.columns(2)
                        with col1:
                            churn_counts = df["Prediction"].value_counts()
                            st.bar_chart(churn_counts)
                        with col2:
                            st.write("**Summary Statistics:**")
                            st.write(f"Total Customers: {len(df)}")
                            st.write(f"Predicted Churn: {len(df[df['Prediction'] == 'Churn'])}")
                            avg_prob = df['Probability'].mean()
                            st.write(f"Average Churn Prob: {avg_prob:.2%}")
                            
                        # Download button
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Results as CSV",
                            data=csv,
                            file_name='batch_predictions_results.csv',
                            mime='text/csv',
                        )
                        
                    else:
                        st.error(f"Error from API: {response.text}")
                except Exception as e:
                    st.error(f"An error occurred: {e}")
