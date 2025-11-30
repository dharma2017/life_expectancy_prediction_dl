# Life Expectancy Prediction - Streamlit Deployment

## 📋 Requirements

Create a `requirements.txt` file with the following content:

```txt
streamlit==1.28.0
pandas==2.0.3
numpy==1.24.3
tensorflow==2.15.0
scikit-learn==1.3.0
joblib==1.3.2
plotly==5.17.0
```

## 📁 Required Files

Ensure you have these files in your project directory:

1. `app.py` - The Streamlit application
2. `best_model_final.h5` - Trained model
3. `scaler.pkl` - Feature scaler
4. `label_encoder.pkl` - Label encoder
5. `feature_names.pkl` - Feature names list
6. `model_metadata.json` - Model metadata
7. `model_comparison.csv` - Model comparison results

## 🚀 Installation & Setup

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Verify Files

Make sure all required files are in the same directory as `app.py`:

```bash
ls -la
# Should show:
# app.py
# best_model_final.h5
# scaler.pkl
# label_encoder.pkl
# feature_names.pkl
# model_metadata.json
# model_comparison.csv
```

### Step 3: Run the Streamlit App

```bash
streamlit run app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`

## 🎨 Features

### 1. Home Page
- Welcome message and overview
- Quick statistics and model info
- Navigation guide

### 2. Predict Page
- **Manual Input**: Enter values for individual predictions
- **CSV Upload**: Batch predictions from CSV file
- Real-time predictions with confidence scores
- Probability distribution visualization
- Download prediction results

### 3. Model Performance
- Comprehensive model comparison
- Interactive visualizations
- Overfitting analysis
- Best model metrics

### 4. About Page
- Project information
- Technical details
- Model architecture
- Usage instructions

## 📊 Usage Examples

### Manual Prediction

1. Navigate to "Predict" page
2. Select "Manual Input"
3. Fill in the health and demographic indicators:
   - Adult Mortality
   - Infant Deaths
   - BMI
   - GDP
   - Immunization rates
   - etc.
4. Click "Predict Life Expectancy"
5. View results with confidence scores

### Batch Prediction (CSV)

1. Navigate to "Predict" page
2. Select "Upload CSV"
3. Upload a CSV file with the same features as training data
4. Click "Predict for All Rows"
5. Download results as CSV

### Sample CSV Format

```csv
Adult Mortality,infant deaths,Alcohol,percentage expenditure,Hepatitis B,Measles,BMI,under-five deaths,Polio,Total expenditure,Diphtheria,HIV/AIDS,GDP,Population,thinness 1-19 years
150,10,5,500,80,1000,25,15,85,8,85,1,5000,10000000,5
200,20,3,300,70,2000,22,25,75,6,75,2,3000,5000000,7
```

## 🎯 Customization

### Update Feature Inputs

Modify the input fields in `app.py` to match your dataset features:

```python
# In the Manual Input section
inputs['Your_Feature_Name'] = st.number_input('Display Name', min_value=0.0, value=default_value)
```

### Change Color Scheme

Modify the CSS in the `st.markdown()` section at the top of `app.py`

### Add More Visualizations

Use Plotly or Matplotlib to add custom charts:

```python
import plotly.express as px

fig = px.bar(data, x='x', y='y')
st.plotly_chart(fig)
```

## 🐛 Troubleshooting

### Error: "Model not loaded"
- **Solution**: Ensure all `.h5`, `.pkl`, and `.json` files are in the same directory as `app.py`

### Error: "Feature mismatch"
- **Solution**: Check that your input features match the training features in `feature_names.pkl`

### Error: "Module not found"
- **Solution**: Install missing dependencies: `pip install -r requirements.txt`

### Error: "Port already in use"
- **Solution**: Run on a different port: `streamlit run app.py --server.port 8502`

## 🌐 Deployment Options

### Streamlit Cloud (Free)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Deploy!

### Heroku

```bash
# Create Procfile
echo "web: streamlit run app.py --server.port $PORT" > Procfile

# Create setup.sh
cat > setup.sh << EOF
mkdir -p ~/.streamlit/
echo "[server]
headless = true
port = \$PORT
enableCORS = false
" > ~/.streamlit/config.toml
EOF

# Deploy
heroku create your-app-name
git push heroku main
```

### Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

## 📝 Notes

- The app uses Streamlit's caching (`@st.cache_resource`) for efficient model loading
- Predictions are made in real-time using the trained model
- All preprocessing (scaling, encoding) is handled automatically
- The app is mobile-responsive and works on all devices

## 🔒 Security Considerations

For production deployment:

1. Add authentication if handling sensitive data
2. Implement rate limiting for API calls
3. Validate and sanitize all user inputs
4. Use HTTPS for secure connections
5. Keep dependencies updated

## 📞 Support

For issues or questions:
- Check the troubleshooting section
- Review Streamlit documentation: [docs.streamlit.io](https://docs.streamlit.io)
- Check TensorFlow documentation: [tensorflow.org](https://tensorflow.org)

---

**Happy Predicting! 🎉**
