import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Set page configuration
st.set_page_config(page_title="Heart Disease Prediction Dashboard", layout="wide")

# Load and Preprocess Data (Cached)
@st.cache_data
def load_and_preprocess_data():
    df = pd.read_csv('heart_disease_uci.csv')
    
    # Handle missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())
            
    # Target variable binary
    df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
    
    # Keep original column values for display/input mapping
    original_df = df.copy()
    
    # Encode categorical variables
    le = LabelEncoder()
    categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
    mappings = {}
    for col in categorical_cols:
        # Cast to string to handle mixed types/booleans
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        mappings[col] = dict(zip(le.classes_, le.transform(le.classes_)))
        
    return df, original_df, mappings

# Train Models (Cached)
@st.cache_resource
def train_models(df):
    X = df.drop(['id', 'num', 'target', 'dataset'], axis=1)
    y = df['target']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    }
    
    trained_models = {}
    metrics = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        metrics.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred)
        })
        trained_models[name] = model
        
    return trained_models, scaler, X.columns, pd.DataFrame(metrics)

# Risk Level Helper
def get_risk_level(score):
    if score <= 30:
        return "Low Risk 🟢"
    elif score <= 60:
        return "Moderate Risk 🟡"
    else:
        return "High Risk 🔴"

# Main App Logic
def main():
    st.title("❤️ Heart Disease Prediction Dashboard")
    st.markdown("Predict your heart disease risk using advanced Machine Learning models.")

    # Load data and train models
    df, original_df, mappings = load_and_preprocess_data()
    trained_models, scaler, feature_names, metrics_df = train_models(df)

    # Sidebar for User Input
    st.sidebar.header("User Input Parameters")
    
    def user_input_features():
        inputs = {}
        
        # Categorical Inputs from mappings
        inputs['sex'] = st.sidebar.selectbox('Sex', list(mappings['sex'].keys()))
        inputs['cp'] = st.sidebar.selectbox('Chest Pain Type', list(mappings['cp'].keys()))
        inputs['fbs'] = st.sidebar.selectbox('Fasting Blood Sugar > 120 mg/dl', list(mappings['fbs'].keys()))
        inputs['restecg'] = st.sidebar.selectbox('Resting ECG Results', list(mappings['restecg'].keys()))
        inputs['exang'] = st.sidebar.selectbox('Exercise Induced Angina', list(mappings['exang'].keys()))
        inputs['slope'] = st.sidebar.selectbox('ST Segment Slope', list(mappings['slope'].keys()))
        inputs['thal'] = st.sidebar.selectbox('Thalassemia', list(mappings['thal'].keys()))
        
        # Numerical Inputs
        inputs['age'] = st.sidebar.slider('Age', 0, 100, 50)
        inputs['trestbps'] = st.sidebar.slider('Resting Blood Pressure (mm Hg)', 80, 200, 120)
        inputs['chol'] = st.sidebar.slider('Serum Cholestoral (mg/dl)', 100, 600, 200)
        inputs['thalch'] = st.sidebar.slider('Max Heart Rate Achieved', 60, 220, 150)
        inputs['oldpeak'] = st.sidebar.slider('ST Depression Induced by Exercise', 0.0, 6.0, 1.0)
        inputs['ca'] = st.sidebar.slider('Number of Major Vessels (0-3)', 0, 3, 0)
        
        # Map categorical inputs to encoded values
        encoded_inputs = {}
        for col, val in inputs.items():
            if col in mappings:
                encoded_inputs[col] = mappings[col][val]
            else:
                encoded_inputs[col] = val
                
        return pd.DataFrame([encoded_inputs])[feature_names]

    input_df = user_input_features()

    # Main Page Sections
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Model Prediction & Risk Analysis")
        
        selected_model_name = st.selectbox("Select Model for Prediction", list(trained_models.keys()), index=3) # XGBoost default
        model = trained_models[selected_model_name]
        
        # Scale input and predict
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0][1] * 100
        
        # Display Prediction Result
        risk_level = get_risk_level(prediction_proba)
        
        st.metric(label="Risk Score", value=f"{prediction_proba:.2f}%")
        st.write(f"**Risk Level:** {risk_level}")
        
        if prediction == 1:
            st.error("Prediction: High likelihood of heart disease detected.")
        else:
            st.success("Prediction: Low likelihood of heart disease detected.")

        st.divider()
        
        # Visualizations
        st.subheader("Dataset Insights")
        tab1, tab2 = st.tabs(["Target Distribution", "Feature Importance"])
        
        with tab1:
            fig, ax = plt.subplots()
            sns.countplot(x='target', data=df, palette='viridis', ax=ax)
            ax.set_title('Heart Disease Status (0: No, 1: Yes)')
            st.pyplot(fig)
            
        with tab2:
            rf_model = trained_models['Random Forest']
            importances = rf_model.feature_importances_
            fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
            fig, ax = plt.subplots()
            sns.barplot(x='Importance', y='Feature', data=fi_df, palette='magma', ax=ax)
            ax.set_title('Feature Importance (Random Forest)')
            st.pyplot(fig)

    with col2:
        st.subheader("Model Performance")
        st.dataframe(metrics_df.sort_values(by='F1-Score', ascending=False), hide_index=True)
        
        # Model Comparison Chart
        st.markdown("#### F1-Score Comparison")
        fig, ax = plt.subplots()
        sns.barplot(x='F1-Score', y='Model', data=metrics_df.sort_values(by='F1-Score', ascending=False), palette='coolwarm', ax=ax)
        st.pyplot(fig)
        
        st.info("The models were trained on an 80/20 split of the Cleveland Heart Disease dataset.")

if __name__ == "__main__":
    main()
