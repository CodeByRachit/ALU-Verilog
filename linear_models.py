"""
Linear Models for traffic crash severity prediction
- Logistic Regression
- Linear SVM
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import time

class LinearModels:
    """
    Container for Linear Models
    """
    def __init__(self):
        self.models = {}

    def train_logistic_regression(self, X_train, y_train):
        """
        Train Logistic Regression model
        """
        print("\n" + "="*50)
        print("Training Logistic Regression...")
        print("="*50)

        start_time = time.time()

        # Multi-class logistic regression
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            multi_class='multinomial',
            solver='lbfgs'
        )

        model.fit(X_train, y_train)

        train_time = time.time() - start_time

        self.models['Logistic Regression'] = model

        print(f"Training completed in {train_time:.2f} seconds")

        return model, train_time

    def train_linear_svm(self, X_train, y_train):
        """
        Train Linear SVM model
        """
        print("\n" + "="*50)
        print("Training Linear SVM...")
        print("="*50)

        start_time = time.time()

        # Linear SVM with calibration for probability estimates
        base_model = LinearSVC(
            max_iter=2000,
            random_state=42,
            dual='auto'
        )

        # Calibrate to get probability estimates
        model = CalibratedClassifierCV(base_model, cv=3)
        model.fit(X_train, y_train)

        train_time = time.time() - start_time

        self.models['Linear SVM'] = model

        print(f"Training completed in {train_time:.2f} seconds")

        return model, train_time

    def get_models(self):
        """Return all trained models"""
        return self.models

if __name__ == '__main__':
    # Test linear models
    from preprocessing import CrashDataPreprocessor

    preprocessor = CrashDataPreprocessor()
    df = preprocessor.load_data()
    X, y = preprocessor.preprocess(df)
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

    linear_models = LinearModels()
    linear_models.train_logistic_regression(X_train, y_train)
    linear_models.train_linear_svm(X_train, y_train)

    print("\nLinear models trained successfully!")
