#!/usr/bin/env python3
"""
Traffic Crash Severity Prediction - Inference Script
Make predictions on new crash data
"""
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def create_sample_crash():
    """Create a sample crash scenario for prediction"""
    sample = {
        'Hour': 18,  # 6 PM
        'Day_of_Week': 4,  # Friday
        'Weather_Condition': 'Rain',
        'Road_Condition': 'Wet',
        'Light_Condition': 'Dark',
        'Road_Type': 'Highway',
        'Traffic_Control': 'Signal',
        'Num_Vehicles': 2,
        'Speed_Limit': 65,
        'Driver_Age': 25,
        'Alcohol_Involved': 0,
        'Distraction': 1,
        'Speeding': 1,
        'Urban_Rural': 'Rural',
        'Is_Weekend': 0,
        'Is_Rush_Hour': 1
    }
    return sample

def preprocess_input(crash_data, reference_columns):
    """Preprocess input data to match training format"""
    # Convert to DataFrame
    df = pd.DataFrame([crash_data])
    
    # One-hot encode categorical variables
    categorical_cols = ['Weather_Condition', 'Road_Condition', 'Light_Condition', 
                       'Road_Type', 'Traffic_Control', 'Urban_Rural']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Ensure all columns from training are present
    for col in reference_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    
    # Reorder columns to match training data
    df_encoded = df_encoded[reference_columns]
    
    return df_encoded

def predict_crash_severity(crash_data, model, scaler, reference_columns):
    """Predict crash severity for given crash data"""
    # Preprocess input
    X = preprocess_input(crash_data, reference_columns)
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    # Predict
    prediction = model.predict(X_scaled)[0]
    probabilities = model.predict_proba(X_scaled)[0]
    
    severity_map = {0: 'Minor', 1: 'Moderate', 2: 'Severe', 3: 'Fatal'}
    
    return {
        'predicted_severity': severity_map[prediction],
        'severity_code': int(prediction),
        'probabilities': {
            'Minor': float(probabilities[0]),
            'Moderate': float(probabilities[1]),
            'Severe': float(probabilities[2]),
            'Fatal': float(probabilities[3])
        }
    }

def display_prediction(crash_data, result):
    """Display prediction results in a formatted way"""
    print("\n" + "=" * 80)
    print("TRAFFIC CRASH SEVERITY PREDICTION")
    print("=" * 80)
    
    print("\n📋 CRASH DETAILS:")
    print("-" * 80)
    print(f"  Time: {crash_data['Hour']}:00 (Day {crash_data['Day_of_Week']})")
    print(f"  Weather: {crash_data['Weather_Condition']}")
    print(f"  Road Condition: {crash_data['Road_Condition']}")
    print(f"  Light: {crash_data['Light_Condition']}")
    print(f"  Road Type: {crash_data['Road_Type']}")
    print(f"  Speed Limit: {crash_data['Speed_Limit']} mph")
    print(f"  Vehicles Involved: {crash_data['Num_Vehicles']}")
    print(f"  Driver Age: {crash_data['Driver_Age']}")
    print(f"  Alcohol: {'Yes' if crash_data['Alcohol_Involved'] else 'No'}")
    print(f"  Distraction: {'Yes' if crash_data['Distraction'] else 'No'}")
    print(f"  Speeding: {'Yes' if crash_data['Speeding'] else 'No'}")
    
    print("\n🎯 PREDICTION:")
    print("-" * 80)
    print(f"  Predicted Severity: {result['predicted_severity']}")
    
    print("\n📊 PROBABILITY BREAKDOWN:")
    print("-" * 80)
    for severity, prob in result['probabilities'].items():
        bar_length = int(prob * 50)
        bar = '█' * bar_length + '░' * (50 - bar_length)
        print(f"  {severity:10s} [{bar}] {prob*100:5.1f}%")
    
    print("\n" + "=" * 80)

def main():
    """Main prediction function"""
    print("Loading trained model...")
    
    # Load the dataset to get reference columns
    df = pd.read_csv('/vercel/sandbox/traffic_crash_data.csv')
    df = df.drop('Date', axis=1)
    X = df.drop('Severity', axis=1)
    y = df['Severity']
    
    # Get categorical columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    reference_columns = X_encoded.columns.tolist()
    
    # Train a quick model (in production, you'd load a saved model)
    from sklearn.model_selection import train_test_split
    from sklearn.impute import SimpleImputer
    
    # Handle missing values
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    num_imputer = SimpleImputer(strategy='median')
    X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])
    
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])
    
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
    model.fit(X_train_scaled, y_train)
    
    print("✓ Model loaded successfully!\n")
    
    # Example 1: High-risk scenario
    print("\n" + "=" * 80)
    print("EXAMPLE 1: HIGH-RISK SCENARIO")
    print("=" * 80)
    
    high_risk_crash = {
        'Hour': 2,  # 2 AM
        'Day_of_Week': 5,  # Saturday
        'Weather_Condition': 'Rain',
        'Road_Condition': 'Wet',
        'Light_Condition': 'Dark',
        'Road_Type': 'Highway',
        'Traffic_Control': 'None',
        'Num_Vehicles': 2,
        'Speed_Limit': 75,
        'Driver_Age': 22,
        'Alcohol_Involved': 1,
        'Distraction': 1,
        'Speeding': 1,
        'Urban_Rural': 'Rural',
        'Is_Weekend': 1,
        'Is_Rush_Hour': 0
    }
    
    result = predict_crash_severity(high_risk_crash, model, scaler, reference_columns)
    display_prediction(high_risk_crash, result)
    
    # Example 2: Low-risk scenario
    print("\n" + "=" * 80)
    print("EXAMPLE 2: LOW-RISK SCENARIO")
    print("=" * 80)
    
    low_risk_crash = {
        'Hour': 14,  # 2 PM
        'Day_of_Week': 2,  # Wednesday
        'Weather_Condition': 'Clear',
        'Road_Condition': 'Dry',
        'Light_Condition': 'Daylight',
        'Road_Type': 'Residential',
        'Traffic_Control': 'Stop Sign',
        'Num_Vehicles': 2,
        'Speed_Limit': 25,
        'Driver_Age': 45,
        'Alcohol_Involved': 0,
        'Distraction': 0,
        'Speeding': 0,
        'Urban_Rural': 'Urban',
        'Is_Weekend': 0,
        'Is_Rush_Hour': 0
    }
    
    result = predict_crash_severity(low_risk_crash, model, scaler, reference_columns)
    display_prediction(low_risk_crash, result)
    
    # Example 3: Custom scenario
    print("\n" + "=" * 80)
    print("EXAMPLE 3: CUSTOM SCENARIO")
    print("=" * 80)
    
    custom_crash = create_sample_crash()
    result = predict_crash_severity(custom_crash, model, scaler, reference_columns)
    display_prediction(custom_crash, result)
    
    print("\n" + "=" * 80)
    print("💡 TIP: Modify the crash scenarios in predict.py to test different conditions!")
    print("=" * 80)

if __name__ == "__main__":
    main()
