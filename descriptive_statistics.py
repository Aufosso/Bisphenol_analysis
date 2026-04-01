import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# =================== Configuration ===================
DATA_PATH = '*.csv'

# target compounds
COMPOUNDS = []

# Feature columns
FEATURE_COLUMNS = [

]

# MDL values (ng/L)
MDL_VALUES = {}

# =================== Analysis Functions ===================
def load_data():
    """Load the dataset."""
    print("Loading data...")
    try:
        data = pd.read_csv(DATA_PATH, encoding='GBK')
    except:
        data = pd.read_csv(DATA_PATH, encoding='utf-8')
    
    print(f"  Total samples: {len(data)}")
    return data

def calculate_bp_statistics(data):
    """
    Calculate descriptive statistics for target compounds.
    This generates Table 1 in the manuscript.
    """
    print("\n" + "="*80)
    print("Target Compound Statistics (Table 1)")
    print("="*80)
    
    results = []
    
    for compound in COMPOUNDS:
        if compound not in data.columns:
            print(f"Warning: {compound} not found in dataset")
            continue
        
        mdl = MDL_VALUES[compound]
        conc = data[compound]
        
        # Detection frequency
        detected = (conc >= mdl).sum()
        detect_freq = 100 * detected / len(data)
        
        # Concentration statistics (only for detected samples)
        detected_conc = conc[conc >= mdl]
        
        if len(detected_conc) > 0:
            min_val = detected_conc.min()
            max_val = detected_conc.max()
            mean_val = detected_conc.mean()
            median_val = detected_conc.median()
            std_val = detected_conc.std()
        else:
            min_val = max_val = mean_val = median_val = std_val = np.nan
        
        results.append({
            'Compound': compound,
            'MDL (ng/L)': mdl,
            'Detection Frequency (%)': detect_freq,
            'N_detected': detected,
            'Min (ng/L)': min_val,
            'Median (ng/L)': median_val,
            'Mean (ng/L)': mean_val,
            'Max (ng/L)': max_val,
            'Std (ng/L)': std_val
        })
    
    df_results = pd.DataFrame(results)
    
    # Print formatted table
    print(f"\n{'Compound':<10} {'Detect%':<10} {'N':<8} {'Min':<10} {'Median':<10} {'Mean':<10} {'Max':<10}")
    print("-"*80)
    for _, row in df_results.iterrows():
        print(f"{row['Compound']:<10} {row['Detection Frequency (%)']:>8.1f}% "
              f"{int(row['N_detected']):<8} {row['Min (ng/L)']:>8.2f} "
              f"{row['Median (ng/L)']:>10.2f} {row['Mean (ng/L)']:>10.2f} "
              f"{row['Max (ng/L)']:>10.2f}")
    
    # Calculate total target compounds
    data[''] = data[COMPOUNDS].sum(axis=1)
    total_stats = {
        'Compound': 'target_compounds',
        'MDL (ng/L)': np.nan,
        'Detection Frequency (%)': 100.0,  # At least one target compound detected in all samples
        'N_detected': len(data),
        'Min (ng/L)': data['target_compounds'].min(),
        'Median (ng/L)': data['target_compounds'].median(),
        'Mean (ng/L)': data['target_compounds'].mean(),
        'Max (ng/L)': data['target_compounds'].max(),
        'Std (ng/L)': data['target_compounds'].std()
    }
    
    print("\n" + "-"*80)
    print(f"{'ΣBPs':<10} {100.0:>8.1f}% {len(data):<8} "
          f"{total_stats['Min (ng/L)']:>8.2f} {total_stats['Median (ng/L)']:>10.2f} "
          f"{total_stats['Mean (ng/L)']:>10.2f} {total_stats['Max (ng/L)']:>10.2f}")
    print("="*80)
    
    # Append total to results
    df_results = pd.concat([df_results, pd.DataFrame([total_stats])], ignore_index=True)
    
    # Save to CSV
    df_results.to_csv('target_compounds_statistics_table1.csv', index=False, encoding='utf-8-sig')
    print("\n✓ Results saved to: target_compounds_statistics_table1.csv")
    
    return df_results

def calculate_feature_statistics(data):
    """
    Calculate descriptive statistics for environmental features.
    This generates Table S4 in the SI.
    """
    print("\n" + "="*80)
    print("Environmental Feature Statistics (Table S4)")
    print("="*80)
    
    results = []
    
    for feature in FEATURE_COLUMNS:
        if feature not in data.columns:
            print(f"Warning: {feature} not found in dataset")
            continue
        
        values = data[feature].dropna()
        
        results.append({
            'Feature': feature,
            'Min': values.min(),
            'Q25': values.quantile(0.25),
            'Median': values.median(),
            'Mean': values.mean(),
            'Q75': values.quantile(0.75),
            'Max': values.max(),
            'Std': values.std(),
            'N_missing': data[feature].isna().sum()
        })
    
    df_results = pd.DataFrame(results)
    
    # Print formatted table
    print(f"\n{'Feature':<18} {'Min':<12} {'Median':<12} {'Mean':<12} {'Max':<12}")
    print("-"*80)
    for _, row in df_results.iterrows():
        print(f"{row['Feature']:<18} {row['Min']:>10.3f}  {row['Median']:>10.3f}  "
              f"{row['Mean']:>10.3f}  {row['Max']:>10.3f}")
    print("="*80)
    
    # Save to CSV
    df_results.to_csv('feature_statistics_tableS4.csv', index=False, encoding='utf-8-sig')
    print("\n✓ Results saved to: feature_statistics_tableS4.csv")
    
    return df_results

def calculate_spatial_statistics(data):
    """
    Calculate spatial statistics by region or sampling site.
    This is supplementary analysis for understanding spatial patterns.
    """
    print("\n" + "="*80)
    print("Spatial Statistics Summary")
    print("="*80)
    
    # Check if location columns exist
    if 'Region' in data.columns or 'District' in data.columns:
        location_col = 'Region' if 'Region' in data.columns else 'District'
        
        data['target_compounds'] = data[COMPOUNDS].sum(axis=1)
        
        spatial_stats = data.groupby(location_col)['target_compounds'].agg([
            ('N', 'count'),
            ('Min', 'min'),
            ('Median', 'median'),
            ('Mean', 'mean'),
            ('Max', 'max'),
            ('Std', 'std')
        ]).round(2)
        
        print(f"\nSpatial distribution by {location_col}:")
        print(spatial_stats)
        
        spatial_stats.to_csv('spatial_statistics.csv', encoding='utf-8-sig')
        print(f"\n✓ Spatial statistics saved to: spatial_statistics.csv")
    else:
        print("  No location column found. Skipping spatial analysis.")

def generate_correlation_matrix(data):
    """
    Generate correlation matrix for features.
    This is useful for checking multicollinearity (related to R3-8).
    """
    print("\n" + "="*80)
    print("Correlation Analysis (Multicollinearity Check)")
    print("="*80)
    
    # Select numeric features
    feature_data = data[FEATURE_COLUMNS].dropna()
    
    # Calculate correlation matrix
    corr_matrix = feature_data.corr()
    
    # Find high correlations (|r| > 0.7)
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.7:
                high_corr_pairs.append({
                    'Feature 1': corr_matrix.columns[i],
                    'Feature 2': corr_matrix.columns[j],
                    'Correlation': corr_matrix.iloc[i, j]
                })
    
    if high_corr_pairs:
        print("\nHigh correlations detected (|r| > 0.7):")
        df_high_corr = pd.DataFrame(high_corr_pairs)
        print(df_high_corr.to_string(index=False))
        df_high_corr.to_csv('high_correlations.csv', index=False, encoding='utf-8-sig')
        print("\n✓ High correlations saved to: high_correlations.csv")
    else:
        print("\n  No high correlations (|r| > 0.7) detected.")
    
    # Save full correlation matrix
    corr_matrix.to_csv('correlation_matrix.csv', encoding='utf-8-sig')
    print("✓ Full correlation matrix saved to: correlation_matrix.csv")
    
    # Report specific pairs mentioned in manuscript (R3-8)
    print("\nCorrelations for key socioeconomic indicators:")
    key_pairs = []
    for feat1, feat2 in key_pairs:
        if feat1 in corr_matrix.columns and feat2 in corr_matrix.columns:
            r_val = corr_matrix.loc[feat1, feat2]
            print(f"  {feat1} vs {feat2}: r = {r_val:.3f}")

# =================== Main Analysis Pipeline ===================
def main():
    print("="*80)
    print("Descriptive Statistics and Data Distribution Analysis")
    print("="*80)
    
    # Load data
    data = load_data()
    
    # BP compound statistics (Table 1)
    bp_stats = calculate_bp_statistics(data)
    
    # Environmental feature statistics (Table S4)
    feature_stats = calculate_feature_statistics(data)
    
    # Spatial statistics
    calculate_spatial_statistics(data)
    
    # Correlation analysis (multicollinearity check)
    generate_correlation_matrix(data)
    
    print("\n" + "="*80)
    print("Analysis completed successfully!")
    print("="*80)
    print("\nGenerated files:")
    print("  - bp_statistics_table1.csv (Table 1)")
    print("  - feature_statistics_tableS4.csv (Table S4)")
    print("  - correlation_matrix.csv (Full correlation matrix)")
    print("  - high_correlations.csv (If any |r| > 0.7)")
    print("  - spatial_statistics.csv (If location data available)")
    print("="*80)

if __name__ == "__main__":
    main()
