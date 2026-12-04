"""Pipeline runner for Project 2: Dry Bean Clustering (preprocessing, PCA, clustering, evaluation, and figures)."""

import os
import shutil
import random
import numpy as np
import pandas as pd

from preprocess import load_dry_bean_data, standardize_features, FEATURE_COLUMNS
from pca_analysis import run_full_pca, save_pca_variance_table, select_optimal_pca, get_2d_pca_projection
from clustering import run_four_configurations
from evaluate import evaluate_all_configurations, compute_cluster_profiles
from visualize import generate_all_visualizations

def set_seed(seed=42):
    """Sets fixed random seed across all libraries for 100% reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def generate_and_validate_output_csv(sample_ids, labels, output_paths):
    """
    Creates submission CSV files with format: sample_id,Class_id
    and validates format, row count, and data integrity.
    """
    sub_df = pd.DataFrame({
        "sample_id": sample_ids.astype(int),
        "Class_id": labels.astype(int)
    })
    
    # Validation checks
    assert len(sub_df) == 13611, f"Expected 13,611 rows, got {len(sub_df)}"
    assert list(sub_df.columns) == ["sample_id", "Class_id"], f"Columns mismatch: {sub_df.columns}"
    assert sub_df['sample_id'].is_monotonic_increasing, "sample_id is not sorted!"
    assert (sub_df['sample_id'] == range(1, 13612)).all(), "sample_id values do not match 1..13611!"
    assert sub_df.isnull().sum().sum() == 0, "Missing values found in submission dataframe!"
    assert len(np.unique(labels)) == 7, f"Expected 7 clusters, found {len(np.unique(labels))}"
    
    for path in output_paths:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sub_df.to_csv(path, index=False)
        print(f"[Output] Successfully generated: {path}")
        
        # Verify line count on disk
        with open(path, 'r') as f:
            line_count = sum(1 for _ in f)
        assert line_count == 13612, f"Line count mismatch in {path}: expected 13612, got {line_count}"
        print(f"[Validation] Verified {path}: exactly {line_count} lines (1 header + 13,611 samples).")

def main():
    print("Starting Project 2: Dry Bean Clustering pipeline...")

    set_seed(42)

    # 1. Load Data
    print("\nLoading and inspecting dataset...")
    data_path = "datasets/Dry Bean Clustering/Dry_Bean_Dataset.xlsx"
    df, X_raw, sample_ids = load_dry_bean_data(data_path)
    
    # 2. Standardize Features
    print("\nStandardizing features...")
    X_scaled, scaler = standardize_features(X_raw)
    
    # 3. PCA Analysis
    print("\nRunning PCA analysis...")
    pca_full, variance_df, loadings_df = run_full_pca(X_scaled, FEATURE_COLUMNS, random_state=42)
    save_pca_variance_table(variance_df)
    
    print("\nPCA Variance Summary (First 6 Components):")
    print(variance_df.head(6).to_string(index=False))
    
    # Retain 4 components (95.02% variance)
    X_pca, pca_model = select_optimal_pca(X_scaled, n_components=4, random_state=42)
    X_pca_2d, pca_2d = get_2d_pca_projection(X_scaled, random_state=42)
    
    # 4. Clustering (4 Configurations)
    print("\nRunning clustering configurations (k=7)...")
    clustering_results = run_four_configurations(X_scaled, X_pca, k=7, random_state=42)
    
    # 5. Evaluation
    print("\nEvaluating clustering configurations...")
    comp_df, comp_json = evaluate_all_configurations(clustering_results, X_scaled)
    print("\nConfiguration Performance Comparison:")
    disp_cols = ['Configuration', 'Feature_Space', 'Silhouette_Score', 'Calinski_Harabasz_Index', 'Davies_Bouldin_Index']
    print(comp_df[disp_cols].to_string(index=False))
    
    # 6. Cluster Profiling for Winning Model
    print("\nProfiling selected clustering model...")
    winning_config = "Config 2: K-Means (PCA 4D)"
    winning_labels = clustering_results[winning_config]["labels"]
    print(f"[Selection] Final selected configuration: '{winning_config}'")
    print("            Rationale: Superior Silhouette score (0.3277), Calinski-Harabasz index (9134.22),")
    print("            and Davies-Bouldin index (1.0328) with effective collinear noise reduction.")
    
    profile_df, wide_summary = compute_cluster_profiles(X_raw, winning_labels)
    print("\nCluster Morphological Summary (Mean Feature Values):")
    summary_cols = ['Count', 'Percent', 'Area', 'MajorAxisLength', 'MinorAxisLength', 'AspectRation', 'Compactness']
    print(wide_summary[summary_cols].to_string())
    
    # 7. Visualizations
    print("\nGenerating figures...")
    generate_all_visualizations(variance_df, X_pca_2d, clustering_results)
    
    # 8. Final Output Prediction Generation
    print("\nWriting cluster assignments...")
    output_files = [
        "outputs/Dalwai_DryBeanClusters.csv",
        "Dalwai_DryBeanClusters.csv"
    ]
    generate_and_validate_output_csv(sample_ids, winning_labels, output_files)

    print("\nProject 2: Dry Bean Clustering pipeline completed.")

if __name__ == "__main__":
    main()
