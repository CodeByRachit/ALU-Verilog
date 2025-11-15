"""
Main script for Traffic Crash Severity Prediction
Comparing Linear Models vs Tree-Based Models
"""
import warnings
warnings.filterwarnings('ignore')

from preprocessing import CrashDataPreprocessor
from linear_models import LinearModels
from tree_models import TreeModels
from evaluation import ModelEvaluator

def main():
    """
    Main pipeline for training and evaluating models
    """
    print("\n" + "="*70)
    print("TRAFFIC CRASH SEVERITY PREDICTION")
    print("Comparing Linear Models vs Tree-Based Models")
    print("="*70)

    # Step 1: Load and preprocess data
    print("\n[STEP 1] Loading and preprocessing data...")
    preprocessor = CrashDataPreprocessor()
    df = preprocessor.load_data('traffic_crash_data.csv')
    X, y = preprocessor.preprocess(df, fit=True)
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

    # Step 2: Train Linear Models
    print("\n[STEP 2] Training Linear Models...")
    linear_models = LinearModels()

    lr_model, lr_time = linear_models.train_logistic_regression(X_train, y_train)
    svm_model, svm_time = linear_models.train_linear_svm(X_train, y_train)

    # Step 3: Train Tree-Based Models
    print("\n[STEP 3] Training Tree-Based Models...")
    tree_models = TreeModels()

    dt_model, dt_time = tree_models.train_decision_tree(X_train, y_train)
    rf_model, rf_time = tree_models.train_random_forest(X_train, y_train)
    xgb_model, xgb_time = tree_models.train_xgboost(X_train, y_train)

    # Step 4: Evaluate all models
    print("\n[STEP 4] Evaluating all models...")
    evaluator = ModelEvaluator()

    # Evaluate Linear Models
    evaluator.evaluate_model(lr_model, "Logistic Regression", X_test, y_test, lr_time)
    evaluator.evaluate_model(svm_model, "Linear SVM", X_test, y_test, svm_time)

    # Evaluate Tree Models
    evaluator.evaluate_model(dt_model, "Decision Tree", X_test, y_test, dt_time)
    evaluator.evaluate_model(rf_model, "Random Forest", X_test, y_test, rf_time)
    evaluator.evaluate_model(xgb_model, "XGBoost", X_test, y_test, xgb_time)

    # Step 5: Compare models
    print("\n[STEP 5] Comparing all models...")
    comparison_df = evaluator.compare_models()

    # Step 6: Get best model
    best_model_name, best_results = evaluator.get_best_model()

    # Step 7: Generate visualizations
    print("\n[STEP 6] Generating visualizations...")
    evaluator.plot_comparison('model_comparison.png')

    # Final Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    print("\n1. LINEAR MODELS:")
    print("   - Logistic Regression:")
    print(f"     * Accuracy: {evaluator.results['Logistic Regression']['accuracy']:.4f}")
    print(f"     * F1 Score: {evaluator.results['Logistic Regression']['f1_score']:.4f}")
    print(f"     * Recall: {evaluator.results['Logistic Regression']['recall']:.4f}")

    print("\n   - Linear SVM:")
    print(f"     * Accuracy: {evaluator.results['Linear SVM']['accuracy']:.4f}")
    print(f"     * F1 Score: {evaluator.results['Linear SVM']['f1_score']:.4f}")
    print(f"     * Recall: {evaluator.results['Linear SVM']['recall']:.4f}")

    print("\n2. TREE-BASED MODELS:")
    print("   - Decision Tree:")
    print(f"     * Accuracy: {evaluator.results['Decision Tree']['accuracy']:.4f}")
    print(f"     * F1 Score: {evaluator.results['Decision Tree']['f1_score']:.4f}")
    print(f"     * Recall: {evaluator.results['Decision Tree']['recall']:.4f}")

    print("\n   - Random Forest:")
    print(f"     * Accuracy: {evaluator.results['Random Forest']['accuracy']:.4f}")
    print(f"     * F1 Score: {evaluator.results['Random Forest']['f1_score']:.4f}")
    print(f"     * Recall: {evaluator.results['Random Forest']['recall']:.4f}")

    print("\n   - XGBoost:")
    print(f"     * Accuracy: {evaluator.results['XGBoost']['accuracy']:.4f}")
    print(f"     * F1 Score: {evaluator.results['XGBoost']['f1_score']:.4f}")
    print(f"     * Recall: {evaluator.results['XGBoost']['recall']:.4f}")

    print(f"\n3. BEST MODEL: {best_model_name}")
    print(f"   F1 Score: {best_results['f1_score']:.4f}")
    print(f"   Recall: {best_results['recall']:.4f}")
    print(f"   Accuracy: {best_results['accuracy']:.4f}")

    print("\n4. KEY FINDINGS:")
    if best_model_name in ['Random Forest', 'XGBoost', 'Decision Tree']:
        print("   - Tree-based models outperform linear models")
        print("   - Better at capturing non-linear relationships")
        print("   - More suitable for complex categorical features")
        print("   - Recommended for safety-critical applications")
    else:
        print("   - Linear models perform competitively")
        print("   - Faster training time")
        print("   - More interpretable")

    print("\n5. RECOMMENDATIONS:")
    print("   - For production deployment: Use Random Forest or XGBoost")
    print("   - For interpretability: Use Logistic Regression")
    print("   - For real-time predictions: Consider Linear SVM")
    print("   - Focus on RECALL to avoid missing severe crashes")

    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nOutputs generated:")
    print("  - traffic_crash_data.csv (dataset)")
    print("  - model_comparison.png (visualization)")

    return evaluator, comparison_df

if __name__ == '__main__':
    evaluator, comparison = main()
