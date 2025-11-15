"""
Generate a synthetic traffic crash severity dataset for model training
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

np.random.seed(42)

def generate_traffic_crash_data(n_samples=10000):
    """
    Generate synthetic traffic crash data with realistic features
    """
    # Weather conditions
    weather = np.random.choice(['Clear', 'Rain', 'Snow', 'Fog', 'Cloudy'], n_samples,
                               p=[0.5, 0.2, 0.1, 0.05, 0.15])

    # Road conditions
    road_condition = np.random.choice(['Dry', 'Wet', 'Ice', 'Snow'], n_samples,
                                     p=[0.6, 0.25, 0.08, 0.07])

    # Light conditions
    light = np.random.choice(['Daylight', 'Dark_Lights', 'Dark_NoLights', 'Dawn', 'Dusk'],
                            n_samples, p=[0.5, 0.25, 0.1, 0.075, 0.075])

    # Speed limit (mph)
    speed_limit = np.random.choice([25, 35, 45, 55, 65, 75], n_samples,
                                  p=[0.15, 0.25, 0.25, 0.2, 0.1, 0.05])

    # Number of vehicles involved
    num_vehicles = np.random.choice([1, 2, 3, 4], n_samples, p=[0.3, 0.5, 0.15, 0.05])

    # Driver age
    driver_age = np.random.normal(40, 15, n_samples).clip(16, 90)

    # Driver distracted (0 or 1)
    driver_distracted = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])

    # Alcohol involved (0 or 1)
    alcohol_involved = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])

    # Road type
    road_type = np.random.choice(['Highway', 'Urban', 'Rural', 'Residential'], n_samples,
                                p=[0.3, 0.3, 0.2, 0.2])

    # Intersection (0 or 1)
    intersection = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])

    # Time of day (hour)
    hour = np.random.randint(0, 24, n_samples)

    # Generate severity based on features (with realistic correlations)
    severity_score = (
        (weather == 'Rain').astype(int) * 0.5 +
        (weather == 'Snow').astype(int) * 1.0 +
        (weather == 'Fog').astype(int) * 0.8 +
        (road_condition == 'Wet').astype(int) * 0.4 +
        (road_condition == 'Ice').astype(int) * 1.2 +
        (road_condition == 'Snow').astype(int) * 1.0 +
        (light == 'Dark_NoLights').astype(int) * 1.0 +
        (light == 'Dark_Lights').astype(int) * 0.3 +
        (speed_limit / 75) * 1.5 +
        (num_vehicles - 1) * 0.6 +
        np.abs(driver_age - 40) / 50 * 0.5 +
        driver_distracted * 0.8 +
        alcohol_involved * 1.5 +
        (road_type == 'Highway').astype(int) * 0.5 +
        intersection * 0.3 +
        np.random.normal(0, 0.5, n_samples)  # Add noise
    )

    # Convert to severity classes (0: Minor, 1: Serious, 2: Fatal)
    severity = np.zeros(n_samples, dtype=int)
    severity[severity_score > 2.5] = 1  # Serious
    severity[severity_score > 4.0] = 2  # Fatal

    # Create DataFrame
    df = pd.DataFrame({
        'Weather': weather,
        'Road_Condition': road_condition,
        'Light': light,
        'Speed_Limit': speed_limit,
        'Num_Vehicles': num_vehicles,
        'Driver_Age': driver_age,
        'Driver_Distracted': driver_distracted,
        'Alcohol_Involved': alcohol_involved,
        'Road_Type': road_type,
        'Intersection': intersection,
        'Hour': hour,
        'Severity': severity
    })

    return df

if __name__ == '__main__':
    # Generate dataset
    print("Generating synthetic traffic crash dataset...")
    df = generate_traffic_crash_data(n_samples=10000)

    # Save to CSV
    df.to_csv('traffic_crash_data.csv', index=False)

    print(f"\nDataset generated successfully!")
    print(f"Total samples: {len(df)}")
    print(f"\nSeverity distribution:")
    print(df['Severity'].value_counts().sort_index())
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nDataset info:")
    print(df.info())
