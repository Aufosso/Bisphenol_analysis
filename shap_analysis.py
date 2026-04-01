import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

def run_shap_analysis():
    
    # Load the trained model and test data artifacts
    artifacts = joblib.load('trained_model_artifacts.pkl')
    model = artifacts['model']
    X_test_scaled = artifacts['X_test_scaled']
    feature_names = artifacts['feature_names']
    
    X_test_df = pd.DataFrame(X_test_scaled, columns=feature_names)
    
    explainer = shap.Explainer(model, X_test_df)
    shap_values = explainer(X_test_df)
    
    # Draw Summary Plot 
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_df, show=False)
    plt.savefig('shap_summary_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # SHAP importance bar plot
    plt.figure(figsize=(10, 8))
    shap.plots.bar(shap_values, show=False)
    plt.savefig('shap_importance_bar.png', dpi=300, bbox_inches='tight')
    plt.close()

    
    # Generate dependence plots for each feature
    for feature in feature_names:
        plt.figure()
        
        shap.dependence_plot(feature, shap_values.values, X_test_df, show=False)
        plt.savefig(f'shap_dependence_{feature}.png', bbox_inches='tight')
        plt.close()

    shap.initjs()
    
    # use force plot for the first test instance
    interactive_plot = shap.force_plot(
        shap_values.base_values[0] if isinstance(shap_values.base_values, (list, np.ndarray)) else shap_values.base_values, 
        shap_values.values, 
        X_test_df
    )
    
    # save the interactive plot as an HTML file
    shap.save_html('shap_interactive_force_plot.html', interactive_plot)
    
    print("SHAP analysis completed. Static images and interactive HTML have been saved.")

if __name__ == "__main__":
    run_shap_analysis()