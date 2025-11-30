"""
Life Expectancy Prediction Streamlit App
==========================================
A web application for predicting life expectancy using trained deep learning models
"""

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Life Expectancy Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and preprocessing objects
@st.cache_resource
def load_model_artifacts():
    """Load all saved model artifacts"""
    try:
        # Load model
        model = keras.models.load_model('best_model_final.h5')
        
        # Load preprocessing objects
        scaler = joblib.load('scaler.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        feature_names = joblib.load('feature_names.pkl')
        
        # Load metadata
        with open('model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        # Load comparison data
        comparison_df = pd.read_csv('model_comparison.csv')
        
        return model, scaler, label_encoder, feature_names, metadata, comparison_df
    except Exception as e:
        st.error(f"Error loading model artifacts: {str(e)}")
        st.info("Please ensure all required files are in the same directory")
        return None, None, None, None, None, None

# Load artifacts
model, scaler, label_encoder, feature_names, metadata, comparison_df = load_model_artifacts()

# Main title
st.markdown('<h1 class="main-header">🏥 Life Expectancy Prediction System</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/health-graph.png", width=100)
    st.title("Navigation")
    
    page = st.radio(
        "Select Page",
        ["🏠 Home", "🔮 Predict", "📊 Model Performance", "ℹ️ About"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    if metadata:
        st.markdown("### Model Info")
        st.info(f"**Best Model:** {metadata['best_model']}")
        st.success(f"**Accuracy:** {metadata['test_accuracy']:.2%}")
        st.metric("Features", metadata['n_features'])
        st.metric("Classes", metadata['n_classes'])

# HOME PAGE
if page == "🏠 Home":
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("## Welcome to Life Expectancy Predictor!")
        st.write("""
        This application uses advanced **Deep Learning** models to predict life expectancy 
        based on various health and socioeconomic factors.
        
        ### 🎯 Features:
        - **Multiple Models**: ANN, CNN, and Tuned models
        - **High Accuracy**: State-of-the-art predictions
        - **Easy to Use**: Simple interface for predictions
        - **Comprehensive Analysis**: Detailed model performance metrics
        
        ### 📈 How It Works:
        1. Navigate to the **Predict** page
        2. Enter the required health and demographic information
        3. Get instant predictions with confidence scores
        4. View detailed analysis and insights
        
        ### 🔬 Model Details:
        - **Training Dataset**: Life Expectancy Data from WHO
        - **Algorithm**: Deep Neural Networks (ANN/CNN)
        - **Features**: {n_features} health and socioeconomic indicators
        - **Categories**: Low, Medium, and High life expectancy
        """.format(n_features=metadata['n_features'] if metadata else 'Multiple'))
    
    with col2:
        st.image("https://img.icons8.com/color/480/000000/artificial-intelligence.png")
        
        if metadata and comparison_df is not None:
            st.markdown("### 📊 Quick Stats")
            st.metric("Best Model", metadata['best_model'], delta="Optimized")
            st.metric("Test Accuracy", f"{metadata['test_accuracy']:.2%}")
            st.metric("Total Features", metadata['n_features'])

# PREDICT PAGE
elif page == "🔮 Predict":
    st.markdown('<h2 class="sub-header">Make Predictions</h2>', unsafe_allow_html=True)
    
    if model is None:
        st.error("Model not loaded. Please check if all files are present.")
    else:
        # Input method selection
        input_method = st.radio(
            "Choose Input Method:",
            ["Manual Input", "Upload CSV"],
            horizontal=True
        )
        
        if input_method == "Manual Input":
            st.info("Enter the values for prediction (example values shown)")
            
            # Create input form - adjust these fields based on your actual features
            with st.form("prediction_form"):
                st.subheader("Health Indicators")
                col1, col2, col3 = st.columns(3)
                
                # You'll need to customize these inputs based on your actual features
                inputs = {}
                
                # Example inputs - modify according to your feature_names
                with col1:
                    inputs['Adult Mortality'] = st.number_input('Adult Mortality', min_value=0.0, max_value=1000.0, value=150.0)
                    inputs['infant deaths'] = st.number_input('Infant Deaths', min_value=0.0, value=10.0)
                    inputs['Alcohol'] = st.number_input('Alcohol Consumption', min_value=0.0, max_value=20.0, value=5.0)
                
                with col2:
                    inputs['percentage expenditure'] = st.number_input('Health Expenditure %', min_value=0.0, value=500.0)
                    inputs['Hepatitis B'] = st.number_input('Hepatitis B Immunization %', min_value=0.0, max_value=100.0, value=80.0)
                    inputs['Measles'] = st.number_input('Measles Cases', min_value=0.0, value=1000.0)
                
                with col3:
                    inputs['BMI'] = st.number_input('Average BMI', min_value=0.0, max_value=100.0, value=25.0)
                    inputs['under-five deaths'] = st.number_input('Under-Five Deaths', min_value=0.0, value=15.0)
                    inputs['Polio'] = st.number_input('Polio Immunization %', min_value=0.0, max_value=100.0, value=85.0)
                
                st.subheader("Economic & Development Indicators")
                col4, col5, col6 = st.columns(3)
                
                with col4:
                    inputs['Total expenditure'] = st.number_input('Total Health Expenditure', min_value=0.0, value=8.0)
                    inputs['Diphtheria'] = st.number_input('Diphtheria Immunization %', min_value=0.0, max_value=100.0, value=85.0)
                
                with col5:
                    inputs['HIV/AIDS'] = st.number_input('HIV/AIDS Deaths per 1000', min_value=0.0, value=1.0)
                    inputs['GDP'] = st.number_input('GDP per Capita', min_value=0.0, value=5000.0)
                
                with col6:
                    inputs['Population'] = st.number_input('Population (millions)', min_value=0.0, value=10.0)
                    inputs['thinness 1-19 years'] = st.number_input('Thinness 1-19 years %', min_value=0.0, max_value=100.0, value=5.0)
                
                # Add more fields as needed based on your feature_names
                
                submit_button = st.form_submit_button("🔮 Predict Life Expectancy", use_container_width=True)
                
                if submit_button:
                    with st.spinner('Making prediction...'):
                        try:
                            # Create DataFrame from inputs
                            input_df = pd.DataFrame([inputs])
                            
                            # Align with training features (handle missing features)
                            for feature in feature_names:
                                if feature not in input_df.columns:
                                    input_df[feature] = 0
                            
                            input_df = input_df[feature_names]
                            
                            # Scale the input
                            input_scaled = scaler.transform(input_df)
                            
                            # Make prediction
                            prediction_probs = model.predict(input_scaled, verbose=0)
                            prediction_class = np.argmax(prediction_probs, axis=1)[0]
                            confidence = prediction_probs[0][prediction_class] * 100
                            
                            # Get class name
                            class_name = label_encoder.inverse_transform([prediction_class])[0]
                            
                            # Display results
                            st.markdown("---")
                            st.markdown("## 🎯 Prediction Results")
                            
                            col_res1, col_res2, col_res3 = st.columns(3)
                            
                            with col_res1:
                                st.markdown(f"""
                                <div class="prediction-box">
                                    <h2>Predicted Category</h2>
                                    <h1>{class_name}</h1>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            with col_res2:
                                st.markdown(f"""
                                <div class="prediction-box">
                                    <h2>Confidence</h2>
                                    <h1>{confidence:.1f}%</h1>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            with col_res3:
                                # Estimated range based on category
                                if class_name == 'Low':
                                    est_range = "40-60 years"
                                elif class_name == 'Medium':
                                    est_range = "60-75 years"
                                else:
                                    est_range = "75-90 years"
                                
                                st.markdown(f"""
                                <div class="prediction-box">
                                    <h2>Estimated Range</h2>
                                    <h1>{est_range}</h1>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Probability distribution
                            st.markdown("### 📊 Class Probabilities")
                            prob_df = pd.DataFrame({
                                'Category': ['Low', 'Medium', 'High'],
                                'Probability': prediction_probs[0] * 100
                            })
                            
                            fig = px.bar(
                                prob_df,
                                x='Category',
                                y='Probability',
                                color='Probability',
                                color_continuous_scale='viridis',
                                text='Probability'
                            )
                            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                            fig.update_layout(showlegend=False, height=400)
                            st.plotly_chart(fig, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"Error making prediction: {str(e)}")
                            st.info("Please ensure all required fields are filled correctly")
        
        else:  # Upload CSV
            st.info("Upload a CSV file with the same features as the training data")
            uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
            
            if uploaded_file is not None:
                try:
                    # Read the CSV
                    input_data = pd.read_csv(uploaded_file)
                    st.write("### Uploaded Data Preview")
                    st.dataframe(input_data.head())
                    
                    if st.button("🔮 Predict for All Rows", use_container_width=True):
                        with st.spinner('Making predictions...'):
                            # Align features
                            for feature in feature_names:
                                if feature not in input_data.columns:
                                    input_data[feature] = 0
                            
                            input_aligned = input_data[feature_names]
                            
                            # Scale
                            input_scaled = scaler.transform(input_aligned)
                            
                            # Predict
                            predictions_probs = model.predict(input_scaled, verbose=0)
                            predictions_class = np.argmax(predictions_probs, axis=1)
                            predictions_confidence = np.max(predictions_probs, axis=1) * 100
                            
                            # Create results DataFrame
                            results_df = input_data.copy()
                            results_df['Predicted_Category'] = label_encoder.inverse_transform(predictions_class)
                            results_df['Confidence_%'] = predictions_confidence
                            
                            st.success(f"✅ Predictions completed for {len(results_df)} rows!")
                            st.dataframe(results_df)
                            
                            # Download button
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Predictions",
                                data=csv,
                                file_name='predictions.csv',
                                mime='text/csv',
                                use_container_width=True
                            )
                            
                            # Summary statistics
                            st.markdown("### 📊 Prediction Summary")
                            col1, col2, col3 = st.columns(3)
                            
                            category_counts = results_df['Predicted_Category'].value_counts()
                            
                            with col1:
                                st.metric("Low Category", category_counts.get('Low', 0))
                            with col2:
                                st.metric("Medium Category", category_counts.get('Medium', 0))
                            with col3:
                                st.metric("High Category", category_counts.get('High', 0))
                            
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")

# MODEL PERFORMANCE PAGE
elif page == "📊 Model Performance":
    st.markdown('<h2 class="sub-header">Model Performance Analysis</h2>', unsafe_allow_html=True)
    
    if comparison_df is not None:
        # Model comparison
        st.markdown("### 🏆 Model Comparison")
        st.dataframe(comparison_df.style.highlight_max(axis=0, subset=['Test Accuracy', 'Test Precision', 'Test Recall', 'Test F1-Score']))
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Accuracy comparison
            fig_acc = px.bar(
                comparison_df,
                x='Model',
                y='Test Accuracy',
                color='Model',
                title='Model Accuracy Comparison',
                text='Test Accuracy'
            )
            fig_acc.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig_acc.update_layout(showlegend=False)
            st.plotly_chart(fig_acc, use_container_width=True)
        
        with col2:
            # F1-Score comparison
            fig_f1 = px.bar(
                comparison_df,
                x='Model',
                y='Test F1-Score',
                color='Model',
                title='Model F1-Score Comparison',
                text='Test F1-Score'
            )
            fig_f1.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig_f1.update_layout(showlegend=False)
            st.plotly_chart(fig_f1, use_container_width=True)
        
        # Overfitting analysis
        st.markdown("### 🔍 Overfitting Analysis")
        fig_overfit = px.bar(
            comparison_df,
            x='Model',
            y='Overfitting Gap',
            color='Overfitting Gap',
            color_continuous_scale='RdYlGn_r',
            title='Overfitting Gap (Train - Test Accuracy)',
            text='Overfitting Gap'
        )
        fig_overfit.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig_overfit.add_hline(y=0.05, line_dash="dash", line_color="green", annotation_text="Good Threshold")
        fig_overfit.add_hline(y=0.10, line_dash="dash", line_color="orange", annotation_text="Acceptable Threshold")
        st.plotly_chart(fig_overfit, use_container_width=True)
        
        # Best model highlight
        if metadata:
            st.markdown(f"### ✨ Best Model: **{metadata['best_model']}**")
            
            col1, col2, col3, col4 = st.columns(4)
            best_idx = comparison_df[comparison_df['Model'] == metadata['best_model']].index[0]
            
            with col1:
                st.metric("Accuracy", f"{comparison_df.iloc[best_idx]['Test Accuracy']:.4f}")
            with col2:
                st.metric("Precision", f"{comparison_df.iloc[best_idx]['Test Precision']:.4f}")
            with col3:
                st.metric("Recall", f"{comparison_df.iloc[best_idx]['Test Recall']:.4f}")
            with col4:
                st.metric("F1-Score", f"{comparison_df.iloc[best_idx]['Test F1-Score']:.4f}")
    else:
        st.warning("Model comparison data not available")

# ABOUT PAGE
elif page == "ℹ️ About":
    st.markdown('<h2 class="sub-header">About This Application</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Project Overview
    This Life Expectancy Prediction System uses state-of-the-art **Deep Learning** techniques 
    to predict life expectancy based on various health, economic, and demographic factors.
    
    ### 🧠 Models Used
    1. **Artificial Neural Network (ANN)**
       - Multi-layer dense neural network
       - Batch normalization and dropout for regularization
       - Adam optimizer with adaptive learning rate
    
    2. **Convolutional Neural Network (CNN)**
       - 1D convolutional layers for feature extraction
       - Max pooling and dropout layers
       - Effective for sequential pattern recognition
    
    3. **Tuned Model**
       - Hyperparameter optimization using Keras Tuner
       - Optimized architecture, activation functions, and optimizer
       - Best performing model selected through extensive testing
    
    ### 📊 Dataset
    - **Source**: World Health Organization (WHO) Life Expectancy Data
    - **Features**: Health indicators, immunization rates, economic factors, demographic data
    - **Target**: Life expectancy categorized into Low, Medium, and High
    
    ### 🛠️ Technical Stack
    - **Framework**: TensorFlow / Keras
    - **Web App**: Streamlit
    - **Visualization**: Plotly, Matplotlib, Seaborn
    - **Data Processing**: Pandas, NumPy, Scikit-learn
    
    ### 🔬 Model Performance
    """)
    
    if metadata and comparison_df is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"""
            **Best Model**: {metadata['best_model']}
            
            **Test Accuracy**: {metadata['test_accuracy']:.2%}
            
            **Number of Features**: {metadata['n_features']}
            
            **Classes**: {', '.join(metadata['class_names'])}
            """)
        
        with col2:
            st.success("""
            **Key Features**:
            - ✅ Multiple model comparison
            - ✅ Regularization techniques (Dropout, Early Stopping)
            - ✅ Hyperparameter tuning
            - ✅ Cross-validation
            - ✅ Feature importance analysis
            """)
    
    st.markdown("""
    ### 👨‍💻 Usage Instructions
    1. **Navigate to Predict Page**: Use the sidebar to go to the prediction page
    2. **Choose Input Method**: Select manual input or CSV upload
    3. **Enter Data**: Fill in the required health and demographic information
    4. **Get Predictions**: Click the predict button to get instant results
    5. **Analyze Results**: View confidence scores and probability distributions
    
    ### 📝 Notes
    - Predictions are based on historical data and should not be used as medical advice
    - The model provides probability estimates across three categories
    - For best results, ensure all input values are accurate and within reasonable ranges
    
    ### 🤝 Contact & Support
    For questions, feedback, or issues, please contact the development team.
    
    ---
    
    **Developed with ❤️ using Deep Learning and Streamlit**
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 2rem 0;'>
    <p>Life Expectancy Prediction System | Powered by Deep Learning</p>
    <p>© 2024 | Built with Streamlit and TensorFlow</p>
</div>
""", unsafe_allow_html=True)