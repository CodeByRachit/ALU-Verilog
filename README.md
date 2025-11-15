# Traffic Crash Severity Prediction - Trees vs Linear Models

This project compares Linear Models and Tree-Based Models for predicting traffic crash severity levels (Minor, Serious, Fatal).

## Project Overview

The goal is to evaluate and compare:
- **Linear Models**: Logistic Regression, Linear SVM
- **Tree-Based Models**: Decision Tree, Random Forest, XGBoost

## Results Summary

### Performance Comparison

| Model | Accuracy | F1 Score | Recall | ROC-AUC | Train Time (s) |
|-------|----------|----------|--------|---------|----------------|
| **XGBoost** | **0.7740** | **0.7741** | **0.7740** | **0.8999** | 2.01 |
| **Random Forest** | **0.7635** | **0.7636** | **0.7635** | **0.8885** | 0.32 |
| Linear SVM | 0.7260 | 0.7256 | 0.7260 | 0.8513 | 0.07 |
| Logistic Regression | 0.7240 | 0.7242 | 0.7240 | 0.8573 | 0.03 |
| Decision Tree | 0.7130 | 0.7120 | 0.7130 | 0.8521 | 0.02 |

### Key Findings

1. **Tree-based models outperform linear models** by ~5% in accuracy and F1 score
2. **XGBoost achieved the best performance** across all metrics
3. **Random Forest is a close second** with faster training time
4. Tree models better capture:
   - Non-linear relationships
   - Feature interactions
   - Complex patterns in categorical features

### Most Important Features

Based on XGBoost feature importance:
1. Alcohol Involved (33.0%)
2. Driver Distracted (13.0%)
3. Number of Vehicles (12.6%)
4. Road Condition (10.0%)
5. Weather (7.2%)

## Project Structure

```
.
├── generate_dataset.py      # Generate synthetic traffic crash data
├── preprocessing.py          # Data preprocessing module
├── linear_models.py          # Linear model implementations
├── tree_models.py            # Tree-based model implementations
├── evaluation.py             # Model evaluation and comparison
├── main.py                   # Main training pipeline
├── requirements.txt          # Python dependencies
├── traffic_crash_data.csv    # Generated dataset (10,000 samples)
└── model_comparison.png      # Visualization of results
```

## Setup and Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install numpy pandas scikit-learn xgboost matplotlib seaborn
```

### 2. Run the Complete Pipeline

```bash
python3 main.py
```

This will:
1. Load the dataset
2. Preprocess the data
3. Train all 5 models
4. Evaluate and compare performance
5. Generate visualization

## Dataset Features

The dataset includes 11 features:

**Categorical Features:**
- Weather (Clear, Rain, Snow, Fog, Cloudy)
- Road Condition (Dry, Wet, Ice, Snow)
- Light Condition (Daylight, Dark with/without lights, Dawn, Dusk)
- Road Type (Highway, Urban, Rural, Residential)

**Numerical Features:**
- Speed Limit (25-75 mph)
- Number of Vehicles (1-4)
- Driver Age (16-90)
- Driver Distracted (0/1)
- Alcohol Involved (0/1)
- Intersection (0/1)
- Hour of Day (0-23)

**Target Variable:**
- Severity: 0 (Minor), 1 (Serious), 2 (Fatal)

## Model Details

### Linear Models

**Logistic Regression**
- Multi-class classification
- L-BFGS solver
- Fast training (~0.03s)
- Good interpretability

**Linear SVM**
- LinearSVC with calibration
- Probability estimates enabled
- Fast training (~0.07s)

### Tree-Based Models

**Decision Tree**
- Max depth: 10
- Min samples split: 20
- Fastest training (~0.02s)
- Prone to overfitting

**Random Forest**
- 100 trees
- Max depth: 15
- Parallel processing enabled
- Good balance of performance and speed

**XGBoost**
- 100 estimators
- Max depth: 6
- Learning rate: 0.1
- Best overall performance
- Longer training time (~2s)

## Recommendations

### For Production Deployment
- **Use XGBoost or Random Forest**
- Best accuracy and recall
- Critical for safety applications
- Random Forest if training time is a concern

### For Interpretability
- **Use Logistic Regression**
- Clear feature coefficients
- Easy to explain to stakeholders
- Fast predictions

### For Real-Time Systems
- **Use Linear SVM**
- Fast training and inference
- Reasonable accuracy
- Lower computational requirements

## Evaluation Metrics

The models are evaluated using:
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall**: Ability to find all positive cases (critical for safety)
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Detailed classification breakdown

## Running Individual Components

### Generate Dataset Only
```bash
python3 generate_dataset.py
```

### Test Preprocessing
```bash
python3 preprocessing.py
```

### Train Linear Models Only
```bash
python3 linear_models.py
```

### Train Tree Models Only
```bash
python3 tree_models.py
```

## Future Improvements

1. Use real-world traffic crash datasets (e.g., from Kaggle, NHTSA)
2. Implement hyperparameter tuning (GridSearchCV, RandomizedSearchCV)
3. Add cross-validation for more robust evaluation
4. Implement feature engineering (time-based features, interaction terms)
5. Deploy models using Flask/FastAPI
6. Add model explainability (SHAP values, LIME)
7. Implement ensemble methods combining multiple models

## License

This project is for educational purposes.

## Author

Generated for traffic crash severity prediction analysis.
