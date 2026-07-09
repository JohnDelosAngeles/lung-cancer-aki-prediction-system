# Lung Cancer AKI Prediction System

A machine learning pipeline that predicts the risk of **Acute Kidney Injury (AKI)** within the next 24 hours for **lung cancer ICU patients**.

Inspired by my team's experience competing in the Mayo Clinic Datathon, this project simulates a clinical workflow by cleaning patient data, training an XGBoost model, generating daily AKI risk predictions, explaining predictions using SHAP values, and visualizing patient risk over time.

Following feedback from Mayo Clinic researchers, the project focuses specifically on **lung cancer patients**, the most common cancer population in our dataset, to create a more clinically focused and potentially publishable model.

---

## Features

- Cleans and preprocesses ICU patient data
- Predicts AKI **24 hours in advance**
- Trains an XGBoost classification model
- Uses SHAP values to explain model predictions
- Generates daily patient risk scores
- Produces visualizations of prediction results
- Modular data pipeline with separate preprocessing, training, prediction, and visualization stages

---

## Technologies Used

- Python
- Pandas
- NumPy
- XGBoost
- Scikit-learn
- SHAP
- Matplotlib
- Boto3 (AWS S3 integration)

---

## Project Structure

```
LungCancerAKIPredictionSystem/
│
├── data/
│   ├── sample_aki_dataset.csv
│   ├── cleaned_aki_dataset.csv
│   └── new_patient_data.csv
│
├── model/
│   └── aki_xgb_model.json
│
├── src/
│   ├── clean_dataset.py
│   ├── train_model.py
│   ├── predict_daily_risk.py
│   └── visualize_results.py
│
├── screenshots/
│   ├── cleaned_dataset.png
│   ├── model_training.png
│   ├── daily_predictions.png
│   ├── risk_over_time.png
│   ├── shap_feature_importance.png
│   ├── top_feature_frequency.png
│   ├── risk_distribution.png
│   ├── risk_vs_oliguria.png
│   └── prediction_pipeline.png
│
├── requirements.txt
└── README.md
```

---

## Pipeline Overview

The project follows a four-stage machine learning pipeline.

### 1. Data Cleaning

`clean_dataset.py`

- Loads raw ICU patient data
- Selects relevant clinical features
- Encodes categorical variables
- Handles missing values
- Sorts patient records chronologically
- Saves a cleaned dataset for model training

---

### 2. Model Training

`train_model.py`

- Loads the cleaned dataset
- Creates the prediction target (AKI within the next 24 hours)
- Splits patients into training and testing groups
- Trains an XGBoost classifier
- Evaluates model performance using ROC-AUC
- Saves the trained model

---

### 3. Daily Risk Prediction

`predict_daily_risk.py`

- Loads the trained XGBoost model
- Imports the latest daily ICU patient data
- Predicts each patient's probability of developing AKI within the next 24 hours
- Uses SHAP values to explain each prediction
- Saves prediction results

Example output:

| Patient ID | ICU Day | Predicted Risk |
|------------|---------|----------------|
| 1001 | 4 | 12.4% |
| 1002 | 2 | 81.7% |
| 1003 | 7 | 46.9% |

---

### 4. Visualization

`visualize_results.py`

Generates several visualizations, including:

- AKI Risk Over Time
- SHAP Feature Importance
- Most Frequently Important Features
- Risk Distribution
- Risk vs Lactate
- Risk vs Mean Arterial Pressure
- Risk vs Urine Output
- Risk vs Fluid Balance
- Risk vs Oliguria

---

## Example Screenshots

### Cleaned Dataset

![cleaned_dataset.png](screenshots%2Fcleaned_dataset.png)

### Model Training

![model_training.png](screenshots%2Fmodel_training.png)

### Daily Predictions

![daily_predictions.png](screenshots%2Fdaily_predictions.png)

### AKI Risk Over Time

![risk_over_time_example.png](screenshots%2Frisk_over_time_example.png)

### SHAP Feature Importance

![shap_features.png](screenshots%2Fshap_features.png)

### Risk vs Lactate

![risk_vs_lactate.png](screenshots%2Frisk_vs_lactate.png)

---

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline in order:

```bash
python src/clean_dataset.py
```

```bash
python src/train_model.py
```

```bash
python src/predict_daily_risk.py
```

```bash
python src/visualize_results.py
```

---

## Future Improvements

- Deploy prediction pipeline using AWS
- Automatically load new patient data from Amazon S3
- Schedule daily predictions using cloud services
- Store prediction results in PostgreSQL
- Build an interactive dashboard for clinicians
- Perform hyperparameter optimization
- Train using a larger real-world ICU dataset

---

## Inspiration

This project was inspired by my experience competing in the Mayo Clinic Datathon.

Our team developed an Acute Kidney Injury prediction model using ICU patient data. After presenting our work, Mayo Clinic researchers suggested that we narrow the scope to a specific patient population to improve the clinical relevance of the model. Because lung cancer was the most common cancer represented in our dataset, this project focuses specifically on predicting AKI risk for lung cancer ICU patients while expanding the original prototype into a complete end-to-end machine learning pipeline.