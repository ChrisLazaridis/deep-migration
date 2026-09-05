"""
Gravity/plot_gravity.py
---------------------
Generates comprehensive diagnostic plots for the Gravity Dataset (Dataset C).
This script serves as a one-stop-shop for validating the quality, coverage, and distribution of all features in the Gravity dataset.
Outputs: Gravity/figures_Dataset_C/*.png
Key Plots:
1. Feature Coverage Summary: Bar charts showing the percentage of available data for each feature.
2. Node Missingness: Heatmaps showing which nodes have missing data across features.
3. Temporal Availability: Line plots showing how many nodes have data available for each year.
4. Feature Distributions: Histograms and boxplots for key features to check for outliers and distribution shapes.
5. Dyadic Heatmaps: For matrices like distance, visa restrictions, and colonial history, showing the pairwise values.
"""
import sys
import pandas as pd
from pathlib import Path

# --- CRITICAL FIX: Add current directory to path ---
# This ensures 'import plot' works regardless of where the script is run from
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# Now we can safely import the local module
import plot as plot_lib

# --- CONFIGURATION ---
BASE_DIR = current_dir
CSV_DIR = BASE_DIR / "csvs"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def load_safe(filename):
    """Helper to load CSV if it exists."""
    path = CSV_DIR / filename
    if path.exists():
        print(f"[Load] Loading {filename}...")
        return pd.read_csv(path)
    else:
        print(f"[Warning] {filename} missing!")
        return None

def main():
    print("="*60)
    print("      DATASET C: GRAVITY MODULE VALIDATION REPORT")
    print("="*60)

    # 1. Load All Datasets
    df_econ = load_safe("gravity_dataset_C_annual.csv")
    df_cult = load_safe("gravity_culture_religion.csv")
    df_geo  = load_safe("gravity_geo_matrix.csv")
    df_pol  = load_safe("gravity_policy_dynamic.csv")
    df_res  = load_safe("gravity_resistance_static.csv")

    # 2. Run Plots
    if df_econ is not None:
        print("\n--- Analyzing Economic Data ---")
        plot_lib.export_coverage_summary(df_econ, "Economic", FIG_DIR)
        plot_lib.plot_node_missingness(df_econ, "Economic", FIG_DIR)
        plot_lib.plot_temporal_availability(df_econ, "Economic", FIG_DIR)
        plot_lib.plot_feature_distributions(df_econ, "Economic", FIG_DIR)

    if df_cult is not None:
        print("\n--- Analyzing Culture Data ---")
        plot_lib.export_coverage_summary(df_cult, "Culture", FIG_DIR)
        plot_lib.plot_node_missingness(df_cult, "Culture", FIG_DIR)
        plot_lib.plot_feature_distributions(df_cult, "Culture", FIG_DIR)

    if df_geo is not None:
        print("\n--- Analyzing Geographic Matrix ---")
        plot_lib.plot_dyadic_heatmap(df_geo, "distance_km", "Distance Matrix", "matrix_dist.png", FIG_DIR)
        plot_lib.plot_dyadic_heatmap(df_geo, "contiguity", "Borders", "matrix_borders.png", FIG_DIR, sparse_mode=True)

    if df_pol is not None:
        print("\n--- Analyzing Visa Policy ---")
        plot_lib.plot_temporal_availability(df_pol, "Visa", FIG_DIR)
        plot_lib.plot_dyadic_heatmap(df_pol, "visa", "Visa Restrictions", "matrix_visa.png", FIG_DIR, sparse_mode=True)

    if df_res is not None:
        print("\n--- Analyzing Resistance Factors ---")
        plot_lib.plot_dyadic_heatmap(df_res, "colony", "Colonial History", "matrix_colony.png", FIG_DIR, sparse_mode=True)
        plot_lib.plot_dyadic_heatmap(df_res, "comlang_off", "Common Language", "matrix_lang.png", FIG_DIR, sparse_mode=True)

    print(f"\nDONE. Plots saved to: {FIG_DIR}")

if __name__ == "__main__":
    main()