#!/usr/bin/env python3
"""
Traffic Crash Severity Prediction - Complete ML Pipeline
Comparing Linear Models vs Tree-Based Models
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# Linear Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# Tree-Based Models
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

import warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

class TrafficCrashPredictor:
    """
    Complete ML pipeline for traffic crash severity prediction
    """
    
    def __init__(self, data_path):
        """Initialize with dataset path"""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load the dataset"""
        print("=" * 80)
        print("STEP 1: LOADING DATA")
        print("=" * 80)
        self.df = pd.read_csv(self.data_path)
        print(f"✓ Loaded {len(self.df)} records")
        print(f"✓ Features: {self.df.shape[1]}")
        print(f"\nSeverity Distribution:")
        severity_map = {0: 'Minor', 1: 'Moderate', 2: 'Severe', 3: 'Fatal'}
        for sev, count in self.df['Severity'].value_counts().sort_index().items():
            print(f"  {severity_map[sev]}: {count} ({count/len(self.df)*100:.1f}%)")
        
    def preprocess_data(self):
        """Preprocess the data"""
        print("\n" + "=" * 80)
        print("STEP 2: DATA PREPROCESSING")
        print("=" * 80)
        
        df = self.df.copy()
        
        # Remove Date column (not needed for modeling)
        df = df.drop('Date', axis=1)
        
        # Separate features and target
        X = df.drop('Severity', axis=1)
        y = df['Severity']
        
        print(f"✓ Removed irrelevant columns")
        
        # Handle missing values
        print(f"✓ Handling missing values...")
        
        # Numerical columns - fill with median
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        num_imputer = SimpleImputer(strategy='median')
        X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])
        
        # Categorical columns - fill with mode
        categorical_cols = X.select_dtypes(include=['object']).columns
        cat_imputer = SimpleImputer(strategy='most_frequent')
        X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])
        
        print(f"  - Imputed {len(numerical_cols)} numerical columns")
        print(f"  - Imputed {len(categorical_cols)} categorical columns")
        
        # Encode categorical variables using One-Hot Encoding
        print(f"✓ Encoding categorical variables...")
        X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        print(f"  - Features after encoding: {X_encoded.shape[1]}")
        
        # Split data (80/20)
        print(f"✓ Splitting data (80% train, 20% test)...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_encoded, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"  - Training set: {len(self.X_train)} samples")
        print(f"  - Test set: {len(self.X_test)} samples")
        
        # Scale features (important for Linear Models)
        print(f"✓ Scaling features...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Store unscaled versions for tree models
        self.X_train_unscaled = self.X_train.values
        self.X_test_unscaled = self.X_test.values
        
        print(f"✓ Preprocessing complete!")
        
    def build_models(self):
        """Build all models"""
        print("\n" + "=" * 80)
        print("STEP 3: BUILDING MODELS")
        print("=" * 80)
        
        # Linear Models (use scaled data)
        print("\n--- Linear Models ---")
        
        print("1. Logistic Regression...")
        self.models['Logistic Regression'] = LogisticRegression(
            max_iter=1000, random_state=42, multi_class='multinomial'
        )
        
        print("2. Linear SVM...")
        self.models['Linear SVM'] = LinearSVC(
            max_iter=2000, random_state=42, dual=False
        )
        
        # Tree-Based Models (use unscaled data)
        print("\n--- Tree-Based Models ---")
        
        print("3. Decision Tree...")
        self.models['Decision Tree'] = DecisionTreeClassifier(
            max_depth=10, min_samples_split=20, random_state=42
        )
        
        print("4. Random Forest...")
        self.models['Random Forest'] = RandomForestClassifier(
            n_estimators=100, max_depth=15, min_samples_split=10,
            random_state=42, n_jobs=-1
        )
        
        print("5. XGBoost...")
        self.models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=100, max_depth=7, learning_rate=0.1,
            random_state=42, eval_metric='mlogloss'
        )
        
        print(f"\n✓ Built {len(self.models)} models")
        
    def train_and_evaluate(self):
        """Train and evaluate all models"""
        print("\n" + "=" * 80)
        print("STEP 4: TRAINING AND EVALUATION")
        print("=" * 80)
        
        linear_models = ['Logistic Regression', 'Linear SVM']
        
        for name, model in self.models.items():
            print(f"\n{'='*60}")
            print(f"Training: {name}")
            print(f"{'='*60}")
            
            # Use scaled data for linear models, unscaled for tree models
            if name in linear_models:
                X_train = self.X_train_scaled
                X_test = self.X_test_scaled
            else:
                X_train = self.X_train_unscaled
                X_test = self.X_test_unscaled
            
            # Train
            model.fit(X_train, self.y_train)
            print(f"✓ Training complete")
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            # ROC-AUC (for multiclass)
            try:
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_test)
                    roc_auc = roc_auc_score(self.y_test, y_pred_proba, multi_class='ovr', average='weighted')
                elif hasattr(model, 'decision_function'):
                    y_decision = model.decision_function(X_test)
                    roc_auc = roc_auc_score(self.y_test, y_decision, multi_class='ovr', average='weighted')
                else:
                    roc_auc = None
            except:
                roc_auc = None
            
            # Store results
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred)
            }
            
            # Print metrics
            print(f"\nMetrics:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            if roc_auc:
                print(f"  ROC-AUC:   {roc_auc:.4f}")
            
    def compare_models(self):
        """Compare all models"""
        print("\n" + "=" * 80)
        print("STEP 5: MODEL COMPARISON")
        print("=" * 80)
        
        # Create comparison DataFrame
        comparison_data = []
        for name, results in self.results.items():
            comparison_data.append({
                'Model': name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score'],
                'ROC-AUC': results['roc_auc'] if results['roc_auc'] else 0
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        print("\n" + comparison_df.to_string(index=False))
        
        # Save comparison
        comparison_df.to_csv('/vercel/sandbox/model_comparison.csv', index=False)
        print(f"\n✓ Comparison saved to: model_comparison.csv")
        
        return comparison_df
    
    def visualize_results(self):
        """Create visualizations"""
        print("\n" + "=" * 80)
        print("STEP 6: CREATING VISUALIZATIONS")
        print("=" * 80)
        
        # 1. Model Comparison Bar Chart
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
            ax = axes[idx // 2, idx % 2]
            
            model_names = list(self.results.keys())
            values = [self.results[name][metric] for name in model_names]
            
            colors = ['#3498db' if 'Logistic' in name or 'SVM' in name else '#2ecc71' 
                     for name in model_names]
            
            bars = ax.bar(range(len(model_names)), values, color=colors, alpha=0.8)
            ax.set_xticks(range(len(model_names)))
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.set_ylabel(metric_name)
            ax.set_title(f'{metric_name} Comparison', fontsize=14, fontweight='bold')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('/vercel/sandbox/model_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: model_comparison.png")
        plt.close()
        
        # 2. Confusion Matrices
        n_models = len(self.results)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        severity_labels = ['Minor', 'Moderate', 'Severe', 'Fatal']
        
        for idx, (name, results) in enumerate(self.results.items()):
            ax = axes[idx]
            cm = results['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=severity_labels, yticklabels=severity_labels)
            ax.set_title(f'{name}\nAccuracy: {results["accuracy"]:.3f}', 
                        fontsize=12, fontweight='bold')
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')
        
        # Hide extra subplot
        if n_models < 6:
            axes[n_models].axis('off')
        
        plt.tight_layout()
        plt.savefig('/vercel/sandbox/confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: confusion_matrices.png")
        plt.close()
        
        # 3. Feature Importance (for tree models)
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        tree_models = ['Decision Tree', 'Random Forest', 'XGBoost']
        feature_names = self.X_train.columns
        
        for idx, model_name in enumerate(tree_models):
            ax = axes[idx]
            model = self.results[model_name]['model']
            
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                indices = np.argsort(importances)[-10:]  # Top 10 features
                
                ax.barh(range(len(indices)), importances[indices], color='#2ecc71', alpha=0.8)
                ax.set_yticks(range(len(indices)))
                ax.set_yticklabels([feature_names[i] for i in indices])
                ax.set_xlabel('Importance')
                ax.set_title(f'{model_name}\nTop 10 Features', fontsize=12, fontweight='bold')
                ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/vercel/sandbox/feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: feature_importance.png")
        plt.close()
        
        print("\n✓ All visualizations created!")
    
    def generate_report(self):
        """Generate final report"""
        print("\n" + "=" * 80)
        print("STEP 7: GENERATING FINAL REPORT")
        print("=" * 80)
        
        report = []
        report.append("=" * 80)
        report.append("TRAFFIC CRASH SEVERITY PREDICTION - FINAL REPORT")
        report.append("Linear Models vs Tree-Based Models")
        report.append("=" * 80)
        report.append("")
        
        # Dataset summary
        report.append("1. DATASET SUMMARY")
        report.append("-" * 80)
        report.append(f"Total samples: {len(self.df)}")
        report.append(f"Training samples: {len(self.X_train)}")
        report.append(f"Test samples: {len(self.X_test)}")
        report.append(f"Number of features: {self.X_train.shape[1]}")
        report.append("")
        
        severity_map = {0: 'Minor', 1: 'Moderate', 2: 'Severe', 3: 'Fatal'}
        report.append("Severity Distribution:")
        for sev, count in self.df['Severity'].value_counts().sort_index().items():
            report.append(f"  {severity_map[sev]}: {count} ({count/len(self.df)*100:.1f}%)")
        report.append("")
        
        # Model results
        report.append("2. MODEL PERFORMANCE")
        report.append("-" * 80)
        
        # Sort by F1-Score
        sorted_models = sorted(self.results.items(), 
                              key=lambda x: x[1]['f1_score'], reverse=True)
        
        for rank, (name, results) in enumerate(sorted_models, 1):
            report.append(f"\n{rank}. {name}")
            report.append(f"   Accuracy:  {results['accuracy']:.4f}")
            report.append(f"   Precision: {results['precision']:.4f}")
            report.append(f"   Recall:    {results['recall']:.4f}")
            report.append(f"   F1-Score:  {results['f1_score']:.4f}")
            if results['roc_auc']:
                report.append(f"   ROC-AUC:   {results['roc_auc']:.4f}")
        
        report.append("")
        
        # Best model
        best_model_name = sorted_models[0][0]
        best_results = sorted_models[0][1]
        
        report.append("3. BEST MODEL")
        report.append("-" * 80)
        report.append(f"Model: {best_model_name}")
        report.append(f"F1-Score: {best_results['f1_score']:.4f}")
        report.append(f"Accuracy: {best_results['accuracy']:.4f}")
        report.append("")
        
        # Conclusions
        report.append("4. CONCLUSIONS")
        report.append("-" * 80)
        
        # Determine model type
        linear_models = ['Logistic Regression', 'Linear SVM']
        tree_models = ['Decision Tree', 'Random Forest', 'XGBoost']
        
        best_linear = max([(n, r) for n, r in self.results.items() if n in linear_models],
                         key=lambda x: x[1]['f1_score'])
        best_tree = max([(n, r) for n, r in self.results.items() if n in tree_models],
                       key=lambda x: x[1]['f1_score'])
        
        report.append(f"Best Linear Model: {best_linear[0]} (F1: {best_linear[1]['f1_score']:.4f})")
        report.append(f"Best Tree Model: {best_tree[0]} (F1: {best_tree[1]['f1_score']:.4f})")
        report.append("")
        
        if best_tree[1]['f1_score'] > best_linear[1]['f1_score']:
            report.append("✓ Tree-Based Models outperform Linear Models")
            report.append("  Reasons:")
            report.append("  - Better capture non-linear relationships")
            report.append("  - Handle feature interactions effectively")
            report.append("  - More robust to complex categorical features")
        else:
            report.append("✓ Linear Models perform competitively")
            report.append("  Reasons:")
            report.append("  - Data has strong linear patterns")
            report.append("  - More interpretable results")
            report.append("  - Faster training time")
        
        report.append("")
        report.append("5. RECOMMENDATIONS")
        report.append("-" * 80)
        report.append(f"For Production Deployment: {best_model_name}")
        report.append(f"  - Highest F1-Score: {best_results['f1_score']:.4f}")
        report.append(f"  - Best Recall: {best_results['recall']:.4f} (critical for safety)")
        report.append("")
        report.append("For Interpretability: Logistic Regression")
        report.append("  - Clear feature coefficients")
        report.append("  - Easy to explain to stakeholders")
        report.append("")
        
        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        # Save report
        report_text = "\n".join(report)
        with open('/vercel/sandbox/final_report.txt', 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n✓ Report saved to: final_report.txt")
    
    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        self.load_data()
        self.preprocess_data()
        self.build_models()
        self.train_and_evaluate()
        self.compare_models()
        self.visualize_results()
        self.generate_report()
        
        print("\n" + "=" * 80)
        print("✓ PIPELINE COMPLETE!")
        print("=" * 80)
        print("\nGenerated Files:")
        print("  1. traffic_crash_data.csv - Dataset")
        print("  2. model_comparison.csv - Model metrics")
        print("  3. model_comparison.png - Performance charts")
        print("  4. confusion_matrices.png - Confusion matrices")
        print("  5. feature_importance.png - Feature importance")
        print("  6. final_report.txt - Complete analysis report")
        print("=" * 80)

if __name__ == "__main__":
    # Run the complete pipeline
    predictor = TrafficCrashPredictor('/vercel/sandbox/traffic_crash_data.csv')
    predictor.run_complete_pipeline()
