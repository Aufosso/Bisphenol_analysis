Code Package for Bisphenol Modeling Study

This package contains Python scripts for data preprocessing, machine learning modeling, SHAP analysis, and descriptive statistics, as described in the manuscript:



 Contents

1. model_training_evaluation.py - Machine learning model training and evaluation
2. shap_analysis.py - SHAP analysis and feature importance visualization
3. descriptive_statistics.py - Descriptive statistics and data distribution analysis
4. README.md - This file
   

Input Data Format

The scripts expect a CSV file named *.csv with the following columns: Target Compounds, Environmental Features 



Methodology References

Data Preprocessing

- Non-detect handling: MDL/2 substitution
- Transformation: log1p for skewness > 1.0 
- Extreme values: Q3 + 3×IQR criterion, retained

Model Training

- Train/test split: 80/20, random_state=42 
- Cross-validation: 5-fold CV
- Hyperparameter optimization: Optuna framework with TPE sampler

SHAP Analysis

- Method: TreeExplainer for tree-based models 
- Interpretation: Mean |SHAP value| for feature importance
- Disclaimer: SHAP quantifies contribution within fitted model, does not establish causality

Model Evaluation Metrics

- R² (Coefficient of Determination): Proportion of variance explained
- MAE (Mean Absolute Error): Average absolute prediction error
- RMSE (Root Mean Squared Error): Square root of average squared error


