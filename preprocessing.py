"""
Data preprocessing module for traffic crash severity prediction
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class CrashDataPreprocessor:
    """
    Preprocessor for traffic crash data
    """
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None

    def load_data(self, filepath='traffic_crash_data.csv'):
        """Load the crash data from CSV"""
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} records")
        return df

    def preprocess(self, df, fit=True):
        """
        Preprocess the data:
        - Handle missing values
        - Encode categorical variables
        - Scale numerical features
        """
        df = df.copy()

        # Separate features and target
        X = df.drop('Severity', axis=1)
        y = df['Severity']

        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

        print(f"\nCategorical features: {categorical_cols}")
        print(f"Numerical features: {numerical_cols}")

        # Handle missing values (if any)
        for col in numerical_cols:
            if X[col].isnull().any():
                X[col].fillna(X[col].median(), inplace=True)

        for col in categorical_cols:
            if X[col].isnull().any():
                X[col].fillna(X[col].mode()[0], inplace=True)

        # Encode categorical variables using Label Encoding
        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col])
            else:
                X[col] = self.label_encoders[col].transform(X[col])

        # Scale numerical features
        if fit:
            X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
            self.feature_names = X.columns.tolist()
        else:
            X[numerical_cols] = self.scaler.transform(X[numerical_cols])

        print(f"\nPreprocessed features shape: {X.shape}")
        print(f"Target distribution:\n{y.value_counts().sort_index()}")

        return X, y

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"\nTrain set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        print(f"\nTrain set severity distribution:\n{y_train.value_counts().sort_index()}")
        print(f"\nTest set severity distribution:\n{y_test.value_counts().sort_index()}")

        return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    # Test preprocessing
    preprocessor = CrashDataPreprocessor()
    df = preprocessor.load_data()
    X, y = preprocessor.preprocess(df)
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

    print("\n" + "="*50)
    print("Preprocessing complete!")
    print("="*50)
