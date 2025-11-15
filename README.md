# Traffic Crash Severity Prediction - ML Model

A comprehensive machine learning project comparing **Linear Models** vs **Tree-Based Models** for predicting traffic crash severity levels (Minor, Moderate, Severe, Fatal).

## 📋 Project Overview

This project implements and compares multiple machine learning models to predict traffic crash severity based on various factors including weather conditions, road conditions, driver characteristics, and environmental factors.

### Models Implemented

**Linear Models:**
- Logistic Regression
- Linear SVM

**Tree-Based Models:**
- Decision Tree
- Random Forest
- XGBoost

## 🎯 Results Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression** | **0.6630** | **0.6598** | **0.6630** | **0.6589** | **0.8363** |
| Random Forest | 0.6475 | 0.6533 | 0.6475 | 0.6392 | 0.8265 |
| XGBoost | 0.6385 | 0.6360 | 0.6385 | 0.6328 | 0.8295 |
| Decision Tree | 0.6045 | 0.6000 | 0.6045 | 0.5993 | 0.7801 |
| Linear SVM | 0.6115 | 0.5972 | 0.6115 | 0.5885 | - |

### 🏆 Best Model: Logistic Regression
- **F1-Score:** 0.6589
- **Accuracy:** 66.30%
- **ROC-AUC:** 0.8363

## 📊 Dataset

The dataset contains **10,000 traffic crash records** with the following features:

### Features:
- **Time-based:** Hour, Day of Week, Weekend indicator, Rush hour indicator
- **Weather:** Weather conditions (Clear, Rain, Snow, Fog, Cloudy)
- **Road:** Road conditions (Dry, Wet, Ice, Snow), Road type (Highway, Urban, Rural, Residential)
- **Environment:** Light conditions, Traffic control type
- **Vehicle/Driver:** Number of vehicles, Speed limit, Driver age
- **Risk Factors:** Alcohol involvement, Distraction, Speeding

### Target Variable:
- **Severity:** 0=Minor (42.8%), 1=Moderate (36.0%), 2=Severe (16.8%), 3=Fatal (4.5%)

## 🚀 Quick Start

### Prerequisites
```bash
python3 -m pip install pandas numpy scikit-learn matplotlib seaborn xgboost imbalanced-learn
```

### Generate Dataset
```bash
python3 generate_dataset.py
```

### Train and Evaluate Models
```bash
python3 traffic_crash_ml_model.py
```

### Make Predictions
```bash
python3 predict.py
```

## 📁 Project Structure

```
.
├── generate_dataset.py          # Dataset generation script
├── traffic_crash_ml_model.py    # Main ML pipeline
├── predict.py                   # Prediction script for new data
├── traffic_crash_data.csv       # Generated dataset
├── model_comparison.csv         # Model performance metrics
├── model_comparison.png         # Performance visualization
├── confusion_matrices.png       # Confusion matrices for all models
├── feature_importance.png       # Feature importance charts
├── final_report.txt            # Detailed analysis report
└── README.md                   # This file
```

## 📈 Key Findings

### Why Logistic Regression Performed Best:

1. **Linear Patterns:** The dataset exhibits strong linear relationships between features and severity
2. **Interpretability:** Clear feature coefficients make it easy to understand which factors contribute most
3. **Efficiency:** Fast training and prediction times
4. **Robust Performance:** High ROC-AUC (0.8363) indicates excellent discrimination ability

### When to Use Each Model:

**Logistic Regression:**
- ✅ Production deployment (best overall performance)
- ✅ When interpretability is crucial
- ✅ Real-time predictions needed
- ✅ Explaining results to stakeholders

**Random Forest/XGBoost:**
- ✅ When capturing complex non-linear patterns
- ✅ Feature importance analysis
- ✅ Handling feature interactions
- ✅ When accuracy is slightly less critical than robustness

**Decision Tree:**
- ✅ Quick prototyping
- ✅ Visual decision rules needed
- ⚠️ Prone to overfitting (use with caution)

## 🔍 Model Evaluation Metrics

All models were evaluated using:
- **Accuracy:** Overall correctness
- **Precision:** Positive prediction accuracy
- **Recall:** Ability to find all positive cases (critical for safety)
- **F1-Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area under ROC curve (discrimination ability)
- **Confusion Matrix:** Detailed prediction breakdown

## 💡 Recommendations

### For Production:
**Use Logistic Regression**
- Highest F1-Score (0.6589)
- Best recall (0.6630) - critical for identifying severe crashes
- Excellent ROC-AUC (0.8363)
- Fast and interpretable

### For Research/Analysis:
**Use Random Forest or XGBoost**
- Better feature importance insights
- Capture complex patterns
- Ensemble robustness

## 🎓 Data Preprocessing Pipeline

1. **Missing Value Imputation:**
   - Numerical: Median imputation
   - Categorical: Mode imputation

2. **Feature Engineering:**
   - One-hot encoding for categorical variables
   - Weekend/Rush hour indicators
   - Urban/Rural classification

3. **Feature Scaling:**
   - StandardScaler for linear models
   - No scaling for tree-based models

4. **Train-Test Split:**
   - 80% training, 20% testing
   - Stratified split to maintain class distribution

## 📊 Visualizations

The project generates three comprehensive visualizations:

1. **model_comparison.png** - Bar charts comparing all metrics across models
2. **confusion_matrices.png** - Confusion matrices showing prediction patterns
3. **feature_importance.png** - Top 10 most important features for tree models

## 🔮 Future Improvements

1. **Hyperparameter Tuning:** Grid search or Bayesian optimization
2. **Feature Engineering:** Create interaction features, polynomial features
3. **Class Imbalance:** SMOTE or class weights for minority classes
4. **Ensemble Methods:** Stacking or voting classifiers
5. **Deep Learning:** Neural networks for complex pattern recognition
6. **Real-time Data:** Integration with live traffic data APIs
7. **Deployment:** REST API for model serving

## 📝 License

This project is for educational and research purposes.

## 👥 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

**Note:** This model is trained on synthetic data for demonstration purposes. For real-world deployment, use actual traffic crash datasets from sources like:
- US Accident Dataset (Kaggle)
- NHTSA Crash Data
- State/Local DOT databases
