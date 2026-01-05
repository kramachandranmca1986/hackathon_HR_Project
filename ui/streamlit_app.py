"""
Employee Promotion Prediction - Streamlit UI
Interactive web interface for predicting employee promotions
"""

import streamlit as st
import pickle
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Employee Promotion Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .promoted {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .not-promoted {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and encoders"""
    try:
        with open('promotion_prediction_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('label_encoders.pkl', 'rb') as f:
            label_encoders = pickle.load(f)
        
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        
        return model, label_encoders, feature_names
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def create_feature_importance_chart(model, feature_names):
    """Create feature importance visualization"""
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        importances = model.named_steps['classifier'].feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False).head(10)
        
        # Create bar chart
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title='Top 10 Most Important Features',
            color='Importance',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400, showlegend=False)
        
        return fig
    return None


def make_prediction(input_data, model, label_encoders, feature_names):
    """Make prediction using the loaded model"""
    try:
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        categorical_cols = ['department', 'region', 'education', 'gender', 'recruitment_channel']
        
        for col in categorical_cols:
            if col in label_encoders and col in input_df.columns:
                le = label_encoders[col]
                if input_df[col].iloc[0] not in le.classes_:
                    input_df[col] = le.transform([le.classes_[0]])
                else:
                    input_df[col] = le.transform(input_df[col])
        
        # Handle missing values
        if input_df['previous_year_rating'].isna().any():
            input_df['previous_year_rating'].fillna(3.0, inplace=True)
        
        # Create engineered features
        input_df['experience_per_training'] = input_df['length_of_service'] / (input_df['no_of_trainings'] + 1)
        input_df['age_group'] = pd.cut(input_df['age'], bins=[0, 30, 40, 50, 100], labels=[0, 1, 2, 3]).astype(int)
        input_df['service_group'] = pd.cut(input_df['length_of_service'], bins=[0, 2, 5, 10, 100], labels=[0, 1, 2, 3]).astype(int)
        input_df['score_category'] = pd.cut(input_df['avg_training_score'], bins=[0, 50, 70, 85, 100], labels=[0, 1, 2, 3]).astype(int)
        input_df['performance_indicator'] = input_df['previous_year_rating'] * 2 + input_df['awards_won'] * 3
        
        # Ensure all features are present
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        
        # Select features in correct order
        input_df = input_df[feature_names]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        
        return prediction, probability
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None


def main():
    """Main application"""
    
    # Load model
    model, label_encoders, feature_names = load_model()
    
    if model is None:
        st.error("⚠️ Failed to load model. Please ensure model files are present.")
        return
    
    # Header
    st.markdown("<h1 class='main-header'>📊 Employee Promotion Predictor</h1>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/career.png", width=100)
        st.title("About")
        st.info(
            "This application predicts the likelihood of an employee "
            "being promoted based on their performance, demographics, "
            "and training history."
        )
        
        st.markdown("### How to use:")
        st.markdown("""
        1. Fill in employee details
        2. Click 'Predict Promotion'
        3. View prediction results
        """)
        
        st.markdown("---")
        st.markdown("### Model Info")
        st.success(f"✅ Model: {type(model).__name__}")
        st.info(f"📊 Features: {len(feature_names)}")
    
    # Main content - Two columns
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Employee Information")
        
        # Create tabs for organized input
        tab1, tab2, tab3 = st.tabs(["Personal Info", "Work Details", "Performance"])
        
        with tab1:
            col_a, col_b = st.columns(2)
            with col_a:
                department = st.selectbox(
                    "Department",
                    ['Sales & Marketing', 'Operations', 'Technology', 'Analytics', 
                     'R&D', 'Procurement', 'Finance', 'HR', 'Legal']
                )
                education = st.selectbox(
                    "Education Level",
                    ["Bachelor's", "Master's & above", "Below Secondary"]
                )
                age = st.slider("Age", 18, 65, 30)
            
            with col_b:
                region = st.selectbox(
                    "Region",
                    [f"region_{i}" for i in range(1, 35)]
                )
                gender = st.selectbox("Gender", ["m", "f"])
                recruitment_channel = st.selectbox(
                    "Recruitment Channel",
                    ["sourcing", "other", "referred"]
                )
        
        with tab2:
            col_c, col_d = st.columns(2)
            with col_c:
                length_of_service = st.number_input(
                    "Length of Service (years)",
                    min_value=0,
                    max_value=40,
                    value=5
                )
                no_of_trainings = st.number_input(
                    "Number of Trainings Completed",
                    min_value=0,
                    max_value=10,
                    value=1
                )
            
            with col_d:
                KPIs_met = st.selectbox(
                    "KPIs Met (>80%)",
                    [1, 0],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )
                awards_won = st.selectbox(
                    "Awards Won",
                    [0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )
        
        with tab3:
            col_e, col_f = st.columns(2)
            with col_e:
                previous_year_rating = st.selectbox(
                    "Previous Year Rating",
                    [None, 1.0, 2.0, 3.0, 4.0, 5.0],
                    format_func=lambda x: "Not Rated" if x is None else f"{x:.1f}"
                )
                avg_training_score = st.slider(
                    "Average Training Score",
                    0, 100, 75
                )
            
            with col_f:
                st.markdown("### Performance Summary")
                perf_score = 0
                if KPIs_met == 1:
                    perf_score += 30
                if awards_won == 1:
                    perf_score += 30
                if previous_year_rating and previous_year_rating >= 4:
                    perf_score += 20
                if avg_training_score >= 75:
                    perf_score += 20
                
                st.metric("Performance Score", f"{perf_score}/100")
                st.progress(perf_score / 100)
        
        # Predict button
        st.markdown("---")
        predict_button = st.button("🔮 Predict Promotion", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("📈 Quick Stats")
        
        # Display some quick metrics
        st.metric("Age", age)
        st.metric("Years of Service", length_of_service)
        st.metric("Training Score", avg_training_score)
        st.metric("Trainings Completed", no_of_trainings)
    
    # Prediction section
    if predict_button:
        # Prepare input data
        input_data = {
            'department': department,
            'region': region,
            'education': education,
            'gender': gender,
            'recruitment_channel': recruitment_channel,
            'no_of_trainings': no_of_trainings,
            'age': age,
            'previous_year_rating': previous_year_rating,
            'length_of_service': length_of_service,
            'KPIs_met_more_than_80': KPIs_met,
            'awards_won': awards_won,
            'avg_training_score': avg_training_score
        }
        
        # Make prediction
        with st.spinner("Analyzing employee data..."):
            prediction, probability = make_prediction(input_data, model, label_encoders, feature_names)
        
        if prediction is not None:
            st.markdown("---")
            st.subheader("🎯 Prediction Results")
            
            # Results in columns
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                if prediction == 1:
                    st.success("### ✅ PROMOTED")
                else:
                    st.error("### ❌ NOT PROMOTED")
            
            with res_col2:
                st.metric(
                    "Promotion Probability",
                    f"{probability:.2%}",
                    delta=f"{(probability - 0.5) * 100:.1f}%" if probability > 0.5 else None
                )
            
            with res_col3:
                if probability >= 0.7:
                    confidence = "High"
                    color = "green"
                elif probability >= 0.4:
                    confidence = "Medium"
                    color = "orange"
                else:
                    confidence = "Low"
                    color = "red"
                
                st.markdown(f"### Confidence: <span style='color:{color}'>{confidence}</span>", 
                           unsafe_allow_html=True)
            
            # Probability gauge
            st.markdown("### Promotion Likelihood")
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=probability * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Probability (%)"},
                delta={'reference': 50},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 40], 'color': "lightcoral"},
                        {'range': [40, 70], 'color': "lightyellow"},
                        {'range': [70, 100], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Recommendations
            st.markdown("### 💡 Recommendations")
            
            if prediction == 1:
                st.success("""
                **Congratulations!** This employee shows strong promotion potential.
                - Continue to support their professional development
                - Consider for leadership opportunities
                - Maintain their high performance standards
                """)
            else:
                st.info("""
                **Development Areas:** To improve promotion chances:
                - Encourage participation in more training programs
                - Set clear KPI targets and track progress
                - Provide mentorship opportunities
                - Focus on skill development aligned with career goals
                """)
            
            # Feature importance (if available)
            importance_chart = create_feature_importance_chart(model, feature_names)
            if importance_chart:
                st.markdown("---")
                st.subheader("📊 Key Factors in Prediction")
                st.plotly_chart(importance_chart, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "Employee Promotion Prediction System | Powered by Machine Learning | "
        f"© {datetime.now().year}</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
