"""
Tree-Based Models for traffic crash severity prediction
- Decision Tree
- Random Forest
- XGBoost
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import time

class TreeModels:
    """
    Container for Tree-Based Models
    """
    def __init__(self):
        self.models = {}

    def train_decision_tree(self, X_train, y_train):
        """
        Train Decision Tree model
        """
        print("\n" + "="*50)
        print("Training Decision Tree...")
        print("="*50)

        start_time = time.time()

        model = DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42
        )

        model.fit(X_train, y_train)

        train_time = time.time() - start_time

        self.models['Decision Tree'] = model

        print(f"Training completed in {train_time:.2f} seconds")
        print(f"Tree depth: {model.get_depth()}")
        print(f"Number of leaves: {model.get_n_leaves()}")

        return model, train_time

    def train_random_forest(self, X_train, y_train):
        """
        Train Random Forest model
        """
        print("\n" + "="*50)
        print("Training Random Forest...")
        print("="*50)

        start_time = time.time()

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        train_time = time.time() - start_time

        self.models['Random Forest'] = model

        print(f"Training completed in {train_time:.2f} seconds")
        print(f"Number of trees: {model.n_estimators}")

        # Feature importance
        feature_importance = model.feature_importances_
        print(f"\nTop 5 most important features:")
        if hasattr(X_train, 'columns'):
            feature_names = X_train.columns
            importance_df = list(zip(feature_names, feature_importance))
            importance_df.sort(key=lambda x: x[1], reverse=True)
            for feat, imp in importance_df[:5]:
                print(f"  {feat}: {imp:.4f}")

        return model, train_time

    def train_xgboost(self, X_train, y_train):
        """
        Train XGBoost model
        """
        print("\n" + "="*50)
        print("Training XGBoost...")
        print("="*50)

        start_time = time.time()

        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='mlogloss',
            use_label_encoder=False
        )

        model.fit(X_train, y_train, verbose=False)

        train_time = time.time() - start_time

        self.models['XGBoost'] = model

        print(f"Training completed in {train_time:.2f} seconds")

        # Feature importance
        feature_importance = model.feature_importances_
        print(f"\nTop 5 most important features:")
        if hasattr(X_train, 'columns'):
            feature_names = X_train.columns
            importance_df = list(zip(feature_names, feature_importance))
            importance_df.sort(key=lambda x: x[1], reverse=True)
            for feat, imp in importance_df[:5]:
                print(f"  {feat}: {imp:.4f}")

        return model, train_time

    def get_models(self):
        """Return all trained models"""
        return self.models

if __name__ == '__main__':
    # Test tree models
    from preprocessing import CrashDataPreprocessor

    preprocessor = CrashDataPreprocessor()
    df = preprocessor.load_data()
    X, y = preprocessor.preprocess(df)
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

    tree_models = TreeModels()
    tree_models.train_decision_tree(X_train, y_train)
    tree_models.train_random_forest(X_train, y_train)
    tree_models.train_xgboost(X_train, y_train)

    print("\nTree-based models trained successfully!")
