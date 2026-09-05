"""
Gravity/plot.py
---------------------
Comprehensive Diagnostic Plots for the Gravity Dataset (Dataset C).
This script serves as a one-stop-shop for validating the quality, coverage, and distribution of all features in the Gravity dataset.
Outputs: Gravity/figures_Dataset_C/*.png
Key Plots:
1. Feature Coverage Summary: Bar charts showing the percentage of available data for each feature.
2. Node Missingness: Heatmaps showing which nodes have missing data across features.
3. Temporal Availability: Line plots showing how many nodes have data available for each year.
4. Feature Distributions: Histograms and boxplots for key features to check for outliers and distribution shapes.
5. Dyadic Heatmaps: For matrices like distance, visa restrictions, and colonial history, showing the pairwise values.
"""


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# Setup Style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.2)

def export_coverage_summary(df, dataset_label, output_dir):
    """Saves a CSV summary of missing values."""
    total = len(df)
    stats = []
    keys = ['iso3', 'year', 'source_iso', 'target_iso', 'country']
    features = [c for c in df.columns if c not in keys]
    
    for f in features:
        missing = df[f].isna().sum()
        stats.append({
            'Feature': f,
            'Missing': missing,
            'Available': total - missing,
            'Coverage_%': round(100 * (1 - missing/total), 2)
        })
        
    stats_df = pd.DataFrame(stats).sort_values('Coverage_%', ascending=False)
    save_path = output_dir / f"stats_{dataset_label}.csv"
    stats_df.to_csv(save_path, index=False)
    print(f"[Stats] Saved summary to {save_path}")

def plot_node_missingness(df, dataset_label, output_dir):
    """Visualizes missing data patterns."""
    if df.empty: return
    plt.figure(figsize=(12, 6))
    plot_df = df if len(df) < 5000 else df.sample(5000)
    sns.heatmap(plot_df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title(f"Missingness Matrix: {dataset_label} (Sampled)", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f"missingness_{dataset_label}.png", dpi=200)
    plt.close()

def plot_temporal_availability(df, dataset_label, output_dir):
    """Plots records per year."""
    if 'year' not in df.columns: return
    yearly_counts = df.groupby('year').size()
    plt.figure(figsize=(10, 5))
    yearly_counts.plot(kind='bar', color='#4c72b0', width=0.8)
    plt.title(f"Temporal Coverage: {dataset_label}", fontsize=14)
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.savefig(output_dir / f"temporal_{dataset_label}.png", dpi=200)
    plt.close()

def plot_dyadic_heatmap(df, value_col, title, filename, output_dir, sparse_mode=False):
    """Plots N x N heatmap for dyadic data."""
    try:
        if 'year' in df.columns:
            max_year = df['year'].max()
            df = df[df['year'] == max_year]
            title += f" ({max_year})"
        pivot = df.pivot(index='source_iso', columns='target_iso', values=value_col)
    except Exception as e:
        print(f"[Plot] Could not pivot {title}: {e}")
        return

    plt.figure(figsize=(10, 8))
    cmap = "Blues" if sparse_mode else "viridis"
    sns.heatmap(pivot, cmap=cmap, xticklabels=False, yticklabels=False)
    plt.title(title, fontsize=15)
    plt.xlabel("Destination")
    plt.ylabel("Origin")
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=200)
    plt.close()

def plot_feature_distributions(df, dataset_label, output_dir):
    """Plots histograms for numeric features."""
    numerics = df.select_dtypes(include=[np.number])
    if 'year' in numerics: numerics = numerics.drop(columns=['year'])
    if numerics.empty: return

    cols = numerics.columns[:9]
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(cols):
        plt.subplot(3, 3, i+1)
        sns.histplot(df[col].dropna(), kde=True, color="teal")
        plt.title(col, fontsize=10)
        plt.xlabel("")
    
    plt.suptitle(f"Feature Distributions: {dataset_label}", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_dir / f"dist_{dataset_label}.png", dpi=200)
    plt.close()