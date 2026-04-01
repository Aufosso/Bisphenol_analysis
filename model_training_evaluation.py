import pandas as pd
import numpy as np
import joblib
from scipy.stats import skew
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import optuna
import warnings

from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# =================== config ===================
DATA_PATH = '*.csv'
TARGET_COLUMN = 'target_variable'
RANDOM_SEED = 42
FEATURE_COLUMNS = [ ]

def preprocess_and_train():
    df = pd.read_csv(DATA_PATH)
    
    # Handle non-detect values and convert to numeric
    for col in [TARGET_COLUMN] + FEATURE_COLUMNS:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: float(str(x).replace('<', ''))/2 if '<' in str(x) else float(x))
    
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    
    # data splitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED
    )
    
    # log1p transformation for target variable to handle skewness and stabilize variance
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)
    
    # log1p transformation for skewed features: only apply to continuous features with skewness > 1.0
    skewed_features = []
    X_train_transformed = X_train.copy()
    X_test_transformed = X_test.copy()
    
    for col in FEATURE_COLUMNS:
        # based on training data skewness to avoid data leakage
        if skew(X_train[col]) > 1.0:
            X_train_transformed[col] = np.log1p(X_train[col])
            X_test_transformed[col] = np.log1p(X_test[col])
            skewed_features.append(col)
            
    # Robust Scaling 
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_transformed)
    X_test_scaled = scaler.transform(X_test_transformed)
    
    # ===================  Optuna  ===================
    
    models_config = {
        'PLS': lambda t: PLSRegression(n_components=t.suggest_int('n_components', 1, 18)), 
        
        'ElasticNet': lambda t: ElasticNet(
            alpha=t.suggest_float('alpha', 1e-5, 10.0, log=True), 
            l1_ratio=t.suggest_float('l1_ratio', 0.05, 1.0), 
            random_state=RANDOM_SEED),
            
        'BayesianRidge': lambda t: BayesianRidge(
            alpha_1=t.suggest_float('alpha_1', 1e-8, 1e-4, log=True), 
            alpha_2=t.suggest_float('alpha_2', 1e-8, 1e-4, log=True), 
            lambda_1=t.suggest_float('lambda_1', 1e-8, 1e-4, log=True), 
            lambda_2=t.suggest_float('lambda_2', 1e-8, 1e-4, log=True)), 
            
        'SVM': lambda t: SVR(
            kernel=t.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid', 'linear']), 
            C=t.suggest_float('C', 1e-3, 1000, log=True), 
            gamma=t.suggest_float('gamma', 1e-4, 10.0, log=True), 
            degree=t.suggest_int('degree', 2, 5) if t.params.get('kernel') == 'poly' else 3), 
            
        'MLP': lambda t: MLPRegressor(
            hidden_layer_sizes=(t.suggest_int('l1', 20, 200), t.suggest_int('l2', 10, 100)), 
            activation=t.suggest_categorical('activation', ['relu', 'tanh', 'logistic']), 
            learning_rate_init=t.suggest_float('learning_rate_init', 1e-5, 0.1, log=True), 
            alpha=t.suggest_float('alpha', 1e-6, 1.0, log=True), 
            solver='adam', max_iter=1000, random_state=RANDOM_SEED), 
            
        'DecisionTree': lambda t: DecisionTreeRegressor(
            max_depth=t.suggest_int('max_depth', 2, 32), 
            min_samples_split=t.suggest_int('min_samples_split', 2, 20), 
            min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 20), 
            random_state=RANDOM_SEED),
            
        'RandomForest': lambda t: RandomForestRegressor(
            n_estimators=t.suggest_int('n_estimators', 100, 1000), 
            max_depth=t.suggest_int('max_depth', 5, 50), 
            max_features=t.suggest_categorical('max_features', ['sqrt', 'log2']), 
            min_samples_split=t.suggest_int('min_samples_split', 2, 20), 
            min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 20), 
            random_state=RANDOM_SEED, n_jobs=-1),
            
        'XGBoost': lambda t: XGBRegressor(
            n_estimators=t.suggest_int('n_estimators', 100, 2000), 
            learning_rate=t.suggest_float('learning_rate', 0.005, 0.1, log=True), 
            max_depth=t.suggest_int('max_depth', 3, 10), 
            subsample=t.suggest_float('subsample', 0.5, 1.0), 
            colsample_bytree=t.suggest_float('colsample_bytree', 0.5, 1.0), 
            reg_lambda=t.suggest_float('reg_lambda', 1e-8, 1.0, log=True), 
            reg_alpha=t.suggest_float('reg_alpha', 1e-8, 1.0, log=True), 
            random_state=RANDOM_SEED, n_jobs=-1),
            
        'LightGBM': lambda t: LGBMRegressor(
            n_estimators=t.suggest_int('n_estimators', 200, 2500), 
            learning_rate=t.suggest_float('learning_rate', 0.001, 0.08, log=True), 
            num_leaves=t.suggest_int('num_leaves', 20, 80), 
            reg_alpha=t.suggest_float('reg_alpha', 0.1, 50.0, log=True), 
            reg_lambda=t.suggest_float('reg_lambda', 0.1, 50.0, log=True), 
            random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1) 
    }

    results = []
    best_overall_model = None
    best_r2 = -np.inf

    for name, model_gen in models_config.items():
        study = optuna.create_study(direction='maximize')
        study.optimize(lambda t: cross_val_score(model_gen(t), X_train_scaled, y_train_log, cv=5, scoring='r2').mean(), n_trials=50)
        
        final_model = model_gen(optuna.trial.FixedTrial(study.best_params))
        final_model.fit(X_train_scaled, y_train_log)
        
        y_pred_log = final_model.predict(X_test_scaled)
        y_pred_orig = np.expm1(y_pred_log)
        
        r2 = r2_score(y_test, y_pred_orig)
        results.append({'Model': name, 'R2': r2, 'Params': study.best_params})
        
        if r2 > best_r2:
            best_r2 = r2
            best_overall_model = {
                'model': final_model,
                'scaler': scaler,
                'skewed_features': skewed_features,
                'feature_names': FEATURE_COLUMNS,
                'X_test_scaled': X_test_scaled,
                'y_test_raw': y_test
            }


    joblib.dump(best_overall_model, 'best_model_artifacts.pkl')
    print(f": {max(results, key=lambda x: x['R2'])['Model']}, R²: {best_r2:.4f}")

if __name__ == "__main__":
    preprocess_and_train()