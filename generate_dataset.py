#!/usr/bin/env python3
"""
Generate realistic synthetic traffic crash dataset
Based on real-world traffic crash patterns and distributions
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_traffic_crash_dataset(n_samples=10000):
    """
    Generate synthetic traffic crash dataset with realistic features
    """
    print(f"Generating {n_samples} traffic crash records...")
    
    # Time-related features
    start_date = datetime(2020, 1, 1)
    dates = [start_date + timedelta(days=random.randint(0, 1460)) for _ in range(n_samples)]
    hours = np.random.randint(0, 24, n_samples)
    day_of_week = [d.weekday() for d in dates]
    
    # Weather conditions (with realistic distributions)
    weather_conditions = np.random.choice(
        ['Clear', 'Rain', 'Snow', 'Fog', 'Cloudy'],
        size=n_samples,
        p=[0.50, 0.25, 0.10, 0.05, 0.10]
    )
    
    # Road conditions
    road_conditions = np.random.choice(
        ['Dry', 'Wet', 'Ice', 'Snow'],
        size=n_samples,
        p=[0.55, 0.30, 0.08, 0.07]
    )
    
    # Light conditions
    light_conditions = np.random.choice(
        ['Daylight', 'Dark', 'Dawn/Dusk', 'Dark-Street Lights'],
        size=n_samples,
        p=[0.50, 0.25, 0.10, 0.15]
    )
    
    # Road type
    road_types = np.random.choice(
        ['Highway', 'Urban', 'Rural', 'Residential'],
        size=n_samples,
        p=[0.30, 0.35, 0.20, 0.15]
    )
    
    # Traffic control
    traffic_control = np.random.choice(
        ['Signal', 'Stop Sign', 'Yield', 'None'],
        size=n_samples,
        p=[0.40, 0.25, 0.15, 0.20]
    )
    
    # Number of vehicles involved
    num_vehicles = np.random.choice([1, 2, 3, 4], size=n_samples, p=[0.30, 0.50, 0.15, 0.05])
    
    # Speed limit (mph)
    speed_limits = np.random.choice([25, 35, 45, 55, 65, 75], size=n_samples, p=[0.15, 0.20, 0.25, 0.20, 0.15, 0.05])
    
    # Driver age
    driver_ages = np.random.normal(40, 15, n_samples).astype(int)
    driver_ages = np.clip(driver_ages, 16, 85)
    
    # Alcohol involved (binary)
    alcohol_involved = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])
    
    # Distraction (binary)
    distraction = np.random.choice([0, 1], size=n_samples, p=[0.70, 0.30])
    
    # Speeding (binary)
    speeding = np.random.choice([0, 1], size=n_samples, p=[0.65, 0.35])
    
    # Urban/Rural indicator
    urban_rural = np.where(np.isin(road_types, ['Urban', 'Residential']), 'Urban', 'Rural')
    
    # Weekend indicator
    is_weekend = np.array([1 if dow >= 5 else 0 for dow in day_of_week])
    
    # Rush hour indicator (7-9 AM or 4-7 PM)
    is_rush_hour = np.array([1 if (7 <= h <= 9) or (16 <= h <= 19) else 0 for h in hours])
    
    # Generate severity based on risk factors
    # Severity: 0 = Minor, 1 = Moderate, 2 = Severe, 3 = Fatal
    severity_scores = np.zeros(n_samples)
    
    # Add risk factors
    severity_scores += (weather_conditions != 'Clear') * 0.3
    severity_scores += (road_conditions != 'Dry') * 0.4
    severity_scores += (light_conditions == 'Dark') * 0.5
    severity_scores += (road_types == 'Highway') * 0.6
    severity_scores += (num_vehicles > 2) * 0.4
    severity_scores += (speed_limits >= 55) * 0.7
    severity_scores += ((driver_ages < 25) | (driver_ages > 65)) * 0.3
    severity_scores += alcohol_involved * 1.2
    severity_scores += speeding * 0.8
    severity_scores += distraction * 0.4
    severity_scores += (hours >= 22) * 0.3  # Late night
    severity_scores += (hours <= 5) * 0.3   # Early morning
    
    # Add random noise
    severity_scores += np.random.normal(0, 0.5, n_samples)
    
    # Convert scores to severity categories
    severity = np.zeros(n_samples, dtype=int)
    severity[severity_scores < 1.5] = 0  # Minor (50%)
    severity[(severity_scores >= 1.5) & (severity_scores < 2.5)] = 1  # Moderate (30%)
    severity[(severity_scores >= 2.5) & (severity_scores < 3.5)] = 2  # Severe (15%)
    severity[severity_scores >= 3.5] = 3  # Fatal (5%)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Hour': hours,
        'Day_of_Week': day_of_week,
        'Weather_Condition': weather_conditions,
        'Road_Condition': road_conditions,
        'Light_Condition': light_conditions,
        'Road_Type': road_types,
        'Traffic_Control': traffic_control,
        'Num_Vehicles': num_vehicles,
        'Speed_Limit': speed_limits,
        'Driver_Age': driver_ages,
        'Alcohol_Involved': alcohol_involved,
        'Distraction': distraction,
        'Speeding': speeding,
        'Urban_Rural': urban_rural,
        'Is_Weekend': is_weekend,
        'Is_Rush_Hour': is_rush_hour,
        'Severity': severity
    })
    
    # Add some missing values to make it realistic (5% missing)
    missing_cols = ['Weather_Condition', 'Road_Condition', 'Driver_Age', 'Speed_Limit']
    for col in missing_cols:
        missing_idx = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
        df.loc[missing_idx, col] = np.nan
    
    return df

if __name__ == "__main__":
    # Generate dataset
    df = generate_traffic_crash_dataset(10000)
    
    # Save to CSV
    output_file = '/vercel/sandbox/traffic_crash_data.csv'
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Dataset saved to: {output_file}")
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    print(f"\nSeverity distribution:")
    severity_map = {0: 'Minor', 1: 'Moderate', 2: 'Severe', 3: 'Fatal'}
    severity_counts = df['Severity'].value_counts().sort_index()
    for sev, count in severity_counts.items():
        print(f"  {severity_map[sev]}: {count} ({count/len(df)*100:.1f}%)")
    
    print(f"\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    
    print(f"\nDataset info:")
    print(df.info())
