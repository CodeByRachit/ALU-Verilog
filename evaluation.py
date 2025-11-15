"""
Model evaluation and comparison module
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """
    Evaluate and compare ML models
    """
    def __init__(self):
        self.results = {}

    def evaluate_model(self, model, model_name, X_test, y_test, train_time=None):
        """
        Evaluate a single model and store results
        """
        print(f"\n{'='*50}")
        print(f"Evaluating {model_name}")
        print('='*50)

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        # ROC-AUC for multi-class
        y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
        try:
            roc_auc = roc_auc_score(y_test_bin, y_pred_proba, average='weighted', multi_class='ovr')
        except:
            roc_auc = 0.0

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        # Store results
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'train_time': train_time,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        # Print results
        print(f"\nMetrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {roc_auc:.4f}")
        if train_time:
            print(f"  Train Time: {train_time:.2f}s")

        print(f"\nConfusion Matrix:")
        print(cm)

        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Minor', 'Serious', 'Fatal']))

        return self.results[model_name]

    def compare_models(self):
        """
        Compare all evaluated models
        """
        print("\n" + "="*70)
        print("MODEL COMPARISON")
        print("="*70)

        comparison_df = pd.DataFrame({
            model_name: {
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1 Score': results['f1_score'],
                'ROC-AUC': results['roc_auc'],
                'Train Time (s)': results['train_time'] if results['train_time'] else 0
            }
            for model_name, results in self.results.items()
        }).T

        # Sort by F1 Score
        comparison_df = comparison_df.sort_values('F1 Score', ascending=False)

        print("\n", comparison_df.to_string())

        return comparison_df

    def plot_comparison(self, save_path='model_comparison.png'):
        """
        Plot model comparison
        """
        comparison_df = pd.DataFrame({
            model_name: {
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1 Score': results['f1_score'],
                'ROC-AUC': results['roc_auc']
            }
            for model_name, results in self.results.items()
        }).T

        # Create figure with subplots
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Plot 1: Metrics comparison
        comparison_df.plot(kind='bar', ax=axes[0], rot=45)
        axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Score', fontsize=12)
        axes[0].set_xlabel('Model', fontsize=12)
        axes[0].legend(loc='lower right')
        axes[0].grid(axis='y', alpha=0.3)
        axes[0].set_ylim([0, 1.0])

        # Plot 2: Best model's confusion matrix
        best_model = comparison_df['F1 Score'].idxmax()
        cm = self.results[best_model]['confusion_matrix']

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                   xticklabels=['Minor', 'Serious', 'Fatal'],
                   yticklabels=['Minor', 'Serious', 'Fatal'])
        axes[1].set_title(f'Confusion Matrix - {best_model}', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('True Label', fontsize=12)
        axes[1].set_xlabel('Predicted Label', fontsize=12)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nComparison plot saved to: {save_path}")

        return fig

    def get_best_model(self):
        """
        Return the best performing model based on F1 score
        """
        comparison_df = pd.DataFrame({
            model_name: {'F1 Score': results['f1_score']}
            for model_name, results in self.results.items()
        }).T

        best_model = comparison_df['F1 Score'].idxmax()

        print(f"\n{'='*50}")
        print(f"BEST MODEL: {best_model}")
        print(f"F1 Score: {self.results[best_model]['f1_score']:.4f}")
        print('='*50)

        return best_model, self.results[best_model]

if __name__ == '__main__':
    print("Evaluation module loaded successfully!")
