"""
Gravity/plot_conflict.py
---------------------
Generates diagnostic plots for the UCDP Conflict Data.
Run this to verify that the "War Flag" feature is capturing reality.
Output: Gravity/figures_Dataset_C/*.png
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from project_paths import GRAVITY_RAW_DIR

# Ensure we can import the loader from the same directory
try:
    from conflict_loader import load_organized_violence
except ImportError:
    # If running from root, adjust path
    sys.path.append(str(Path(__file__).parent))
    from conflict_loader import load_organized_violence

def run_conflict_viz():
    # 1. Setup Paths
    base_dir = Path(__file__).resolve().parent
    data_path = GRAVITY_RAW_DIR / "UCDP" / "organizedviolencecy_v25_1.csv"
    out_dir = base_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Viz] Loading conflict data from {data_path.name}...")
    df = load_organized_violence(data_path)
    
    if df is None:
        print("Error: Could not load data. Check path.")
        return

    # Filter for relevant years (Migration dataset is usually 1990+)
    df = df[df['year'] >= 1990]

    # Set Style
    sns.set(style="whitegrid")

    # --- Plot 1: Global Conflict Intensity Over Time ---
    # Confirms if the world is getting more violent (features are non-stationary)
    plt.figure(figsize=(12, 6))
    yearly_sum = df.groupby('year')['total_deaths'].sum()
    sns.lineplot(x=yearly_sum.index, y=yearly_sum.values, marker="o", color="#d62728", linewidth=2.5)
    plt.title("Global Conflict Deaths (1990-2024)", fontsize=16, fontweight='bold')
    plt.ylabel("Total Deaths (State + Non-State + One-Sided)")
    plt.xlabel("Year")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "global_conflict_deaths.png")
    plt.close()

    # --- Plot 2: Top 15 Most Violent Countries ---
    # Verifies mapping: Do we see the expected countries?
    plt.figure(figsize=(12, 8))
    country_sum = df.groupby('iso3')['total_deaths'].sum().sort_values(ascending=False).head(15)
    sns.barplot(x=country_sum.values, y=country_sum.index, palette="Reds_r")
    plt.title("Top 15 Countries by Cumulative Deaths (1990-2024)", fontsize=16)
    plt.xlabel("Total Deaths")
    plt.tight_layout()
    plt.savefig(out_dir / "top_conflict_countries.png")
    plt.close()

    # --- Plot 3: The 'Shock' Check (Specific Case Studies) ---
    # Verifies timing: Does Syria spike in 2011? Ukraine in 2022?
    cases = ['SYR', 'UKR', 'AFG', 'IRQ', 'RWA', 'VEN'] # VEN often has low "Battle Deaths" but high "One-Sided"
    plt.figure(figsize=(12, 6))
    for c in cases:
        subset = df[df['iso3'] == c]
        if not subset.empty:
            plt.plot(subset['year'], subset['total_deaths'], label=c, marker='.', linewidth=2)
            
    plt.title("Conflict Trajectories: Capturing the Shocks", fontsize=16)
    plt.ylabel("Deaths (Log Scale)")
    plt.legend()
    plt.yscale('log') # Log scale is crucial because Rwanda/Syria are outliers
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "conflict_shocks_logscale.png")
    plt.close()

    # --- Plot 4: Heatmap of Conflict Intensity ---
    # Shows the "Regime Switching" signal the model will see
    # Top 30 countries by max intensity
    top_30 = df.groupby('iso3')['total_deaths'].max().sort_values(ascending=False).head(30).index
    subset_map = df[df['iso3'].isin(top_30)]
    
    pivot = subset_map.pivot(index='iso3', columns='year', values='conflict_deaths_log')
    pivot = pivot.fillna(0)
    
    plt.figure(figsize=(16, 12))
    sns.heatmap(pivot, cmap="inferno", cbar_kws={'label': 'Log(Deaths + 1)'}, linewidths=.5)
    plt.title("Conflict Intensity Heatmap (Top 30)", fontsize=16)
    plt.tight_layout()
    plt.savefig(out_dir / "conflict_heatmap.png")
    plt.close()

    print(f"[Viz] Success. Figures saved to {out_dir}")

if __name__ == "__main__":
    run_conflict_viz()
