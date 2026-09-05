"""
Metrics/plots.py
----------------
Reusable plotting utilities for Classification, Regression, and Encoder Diagnostics.
Includes specialized Log-Log plots for sparse migration data.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.metrics import confusion_matrix

# -----------------------------------------------------------------------------
# Regression Plots (DIAGNOSTICS)
# -----------------------------------------------------------------------------
def plot_regression_diagnostics(y_true, y_pred, title, out_path: Path):
    """
    Comprehensive regression diagnostics for Migration flows.
    Panel 1: Log-Log Scatter (True vs Pred). Handles 0s via log1p.
    Panel 2: Residual Histogram (Pred - True).
    Panel 3: Residuals vs True Value (Heteroscedasticity check).
    """
    y_t = y_true.flatten()
    y_p = y_pred.flatten()
    
    # Filter out NaNs if any
    mask = np.isfinite(y_t) & np.isfinite(y_p)
    y_t = y_t[mask]
    y_p = y_p[mask]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # --- 1. True vs Predicted (Log Scale) ---
    # We use log1p for visualization to see the 0s and small flows
    # Hexbin is better for N^2 dense points (40k+)
    hb = axes[0].hexbin(np.log1p(y_t), np.log1p(y_p), gridsize=50, cmap='inferno', mincnt=1)
    axes[0].plot([0, np.log1p(y_t.max())], [0, np.log1p(y_t.max())], 'w--', lw=1)
    axes[0].set_xlabel("Log(True Flow + 1)")
    axes[0].set_ylabel("Log(Pred Flow + 1)")
    axes[0].set_title(f"{title}: True vs Pred")
    fig.colorbar(hb, ax=axes[0], label='Count')

    # --- 2. Residual Histogram ---
    # Residual = Predicted - True
    # We might want residuals in log space for heavy tails, or real space.
    # Let's do Real Space but clipped to avoid outliers ruining the plot
    resid = y_p - y_t
    # Robust scaling for visualization: clip to 5th-95th percentile range
    p05, p95 = np.percentile(resid, 5), np.percentile(resid, 95)
    resid_clipped = np.clip(resid, p05, p95)
    
    axes[1].hist(resid_clipped, bins=50, color='steelblue', alpha=0.7)
    axes[1].axvline(0, color='k', linestyle='--')
    axes[1].set_xlabel("Residual (Pred - True)")
    axes[1].set_title("Residual Distribution (Clipped 5-95%)")
    
    # --- 3. Residuals vs True (Log x-axis) ---
    # Helps see if error grows with flow size
    axes[2].scatter(np.log1p(y_t), resid, alpha=0.3, s=10, color='purple')
    axes[2].axhline(0, color='k', linestyle='--')
    axes[2].set_xlabel("Log(True Flow + 1)")
    axes[2].set_ylabel("Residual (Real Space)")
    axes[2].set_title("Heteroscedasticity Check")
    # Clip y-axis for readability
    axes[2].set_ylim(p05 * 1.5, p95 * 1.5)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def plot_regression_history(history, step_labels, title, out_path: Path):
    """
    Multi-plot for regression metrics to handle different scales.
    Group 1: Max_Error, Group 2: MAE/RMSE, Group 3: ratios and scores.
    """
    metric_groups = [
        ["Max_Error"],
        ["MAE", "RMSE"],
        ["R2", "CPC", "WAPE", "MRE"]
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    if title:
        fig.suptitle(title, fontsize=16)

    for ax, group in zip(axes, metric_groups):
        has_data = False
        for metric in group:
            if metric in history and len(history[metric]) == len(step_labels):
                ax.plot(step_labels, history[metric], marker='o', label=metric)
                has_data = True

        ax.set_ylabel("Metric Value")
        ax.grid(True, alpha=0.3)
        if has_data:
            ax.legend(loc='upper left')

    axes[0].set_title("Worst Case: Maximum Error")
    axes[1].set_title("Average Errors: MAE & RMSE")
    axes[2].set_title("Goodness of Fit: R2, CPC, WAPE")

    plt.sca(axes[2])
    plt.xticks(rotation=45, ha='right')
    axes[2].set_xlabel("Transition")

    plt.tight_layout()
    if title:
        plt.subplots_adjust(top=0.95)

    fig.savefig(out_path)
    plt.close(fig)

# -----------------------------------------------------------------------------
# Encoder Diagnostics Plots
# -----------------------------------------------------------------------------
def plot_encoder_diagnostics(Z, epoch, out_path: Path):
    """
    Visualizes embedding space properties:
    1. Singular Value Spectrum (Collapse Check).
    2. Feature Correlation Matrix (Redundancy Check).
    3. Dimension Variance Histogram.
    """
    fig = plt.figure(figsize=(15, 5))
    fig.suptitle(f"Encoder Diagnostics - Epoch {epoch}")
    
    # 1. Singular Values (Log Scale)
    ax1 = fig.add_subplot(131)
    # Standardize
    Z_c = Z - Z.mean(axis=0)
    s = np.linalg.svd(Z_c, compute_uv=False)
    ax1.plot(np.log(s + 1e-9), marker='o', color='b')
    ax1.set_title("Log Singular Values (Spectrum)")
    ax1.set_xlabel("Index")
    ax1.set_ylabel("Log(Sigma)")
    
    # 2. Correlation Matrix
    ax2 = fig.add_subplot(132)
    corr = np.corrcoef(Z.T)
    sns.heatmap(corr, ax=ax2, cmap='coolwarm', center=0, vmin=-1, vmax=1, square=True, cbar=False)
    ax2.set_title("Feature Correlation Matrix")
    
    # 3. Variance Histogram
    ax3 = fig.add_subplot(133)
    stds = np.std(Z, axis=0)
    ax3.hist(stds, bins=30, color='purple', alpha=0.7)
    ax3.axvline(1.0, color='r', linestyle='--', label="Target (1.0)")
    ax3.set_title("Embedding Dimension Variance")
    ax3.set_xlabel("Std Dev")
    ax3.legend()
    
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def plot_temporal_drift(metrics_history: dict, out_path: Path):
    """Plots Cosine Similarity and L2 Drift over time (Encoder Stability)."""
    steps = range(len(metrics_history["Temp_CosSim"]))
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    color = 'tab:blue'
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Avg Cosine Similarity', color=color)
    ax1.plot(steps, metrics_history["Temp_CosSim"], color=color, marker='o', label="Cosine Sim")
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('L2 Drift', color=color)  
    ax2.plot(steps, metrics_history["Temp_L2Dist"], color=color, marker='x', linestyle='--', label="L2 Drift")
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title("Temporal Stability of Embeddings")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def plot_fold_metrics_grouped(metrics_dict, title, out_path):
    """
    Plots regression metrics for a specific fold, grouped by scale.
    Panel 1: Ratios/Scores. Panel 2: Magnitude errors.
    """
    group_ratios = {k: v for k, v in metrics_dict.items() if k in ["CPC", "R2", "WAPE", "MRE"]}
    group_counts = {k: v for k, v in metrics_dict.items() if k in ["MAE", "RMSE"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    if group_ratios:
        names = list(group_ratios.keys())
        vals = list(group_ratios.values())
        colors = []
        for k in names:
            if k in ["CPC", "R2"]:
                colors.append('#1f77b4')
            elif k in ["WAPE", "MRE"]:
                colors.append('#d62728')
            else:
                colors.append('gray')

        ax1.bar(names, vals, color=colors, alpha=0.8)
        ax1.set_title("Performance Scores (Ratios)")
        ax1.set_ylim(bottom=min(min(vals), 0) - 0.1)
        ax1.axhline(0, color='black', linewidth=0.8)
        ax1.grid(axis='y', linestyle='--', alpha=0.5)

        for i, v in enumerate(vals):
            ax1.text(i, v + (0.02 if v >= 0 else -0.05), f"{v:.3f}", ha='center', fontweight='bold')

    if group_counts:
        names = list(group_counts.keys())
        vals = list(group_counts.values())

        ax2.bar(names, vals, color='orange', alpha=0.8)
        ax2.set_title("Average Errors (Migrants)")
        ax2.grid(axis='y', linestyle='--', alpha=0.5)

        for i, v in enumerate(vals):
            ax2.text(i, v, f"{v:,.0f}", ha='center', va='bottom', fontweight='bold')

    plt.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def plot_regression_history_tower_c(history, labels=None, title="Model Training History", save_path="history.png"):
    """
    Compatible with both dictionary history (Tower C) and list history (LSTM).
    Fixed keyword argument: 'filename' -> 'save_path'.
    """
    plt.figure(figsize=(10, 6))
    
    # Handle Dictionary History (Tower C)
    if isinstance(history, dict):
        for metric, values in history.items():
            plt.plot(values, label=metric)
    
    # Handle List History (Legacy LSTM)
    else:
        # Assuming history object from Keras/Custom with .history attr
        if hasattr(history, 'history'):
            data = history.history
            for k, v in data.items():
                if 'loss' in k or 'val' in k:
                    plt.plot(v, label=k)
    
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_shock_metrics(y_true, y_pred, title, save_path, threshold=0.5):
    """
    Generates a Shock Detection Quadrant Plot.
    - X-axis: True Shock
    - Y-axis: Predicted Shock
    - Color: Classification Category (TP, FP, TN, FN)
    """
    plt.figure(figsize=(8, 8))
    
    # Categorize Points
    categories = []
    for t, p in zip(y_true, y_pred):
        if t > threshold and p > threshold:
            categories.append('Hit (TP)') 
        elif t > threshold and p <= threshold:
            categories.append('Miss (FN)') 
        elif t <= threshold and p > threshold:
            categories.append('False Alarm (FP)') 
        else:
            categories.append('Quiet (TN)') 
            
    # Create DataFrame for Plotting
    df = pd.DataFrame({'True Shock': y_true, 'Pred Shock': y_pred, 'Category': categories})
    
    # Define Colors
    palette = {
        'Hit (TP)': 'green', 
        'Miss (FN)': 'red', 
        'False Alarm (FP)': 'orange', 
        'Quiet (TN)': 'grey'
    }
    
    # Scatter Plot
    sns.scatterplot(
        data=df, x='True Shock', y='Pred Shock', 
        hue='Category', palette=palette, alpha=0.6, s=15
    )
    
    # Quadrant Lines
    plt.axhline(threshold, color='black', linestyle='--', linewidth=1, label=f'Threshold ({threshold})')
    plt.axvline(threshold, color='black', linestyle='--', linewidth=1)
    
    # Perfect Prediction Line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'k:', alpha=0.5)
    
    plt.title(f"{title}")
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_fold_metrics_grouped_with_shock(metrics_dict, title, out_path):
    """
    Plots regression metrics + surge metrics for a specific fold/year, grouped by scale.
    Panel 1: Ratios/Scores (CPC, R2, WAPE, MRE) -> Scale approx 0-1
    Panel 2: Magnitude Errors (MAE, RMSE) -> Scale depends on flow count
    Panel 3: Log-delta surge detection metrics.
    """
    # 1. Define Groups
    # CPC, R2, WAPE, MRE are dimensionless or ratios
    group_ratios = {k: v for k, v in metrics_dict.items() if k in ["CPC", "R2", "WAPE", "MRE"]}
    
    # MAE, RMSE are in units of migrants
    group_counts = {k: v for k, v in metrics_dict.items() if k in ["MAE", "RMSE"]}
    
    # Surge metrics (Precision, Recall, F1, Mass_Capture)
    group_surge = {k: v for k, v in metrics_dict.items() if k in ["Surge_Precision", "Surge_Recall", "Surge_F1", "Surge_Mass_Capture"]}
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax1, ax2, ax3 = axes
    
    # --- Plot Ratios ---
    if group_ratios:
        names = list(group_ratios.keys())
        vals = list(group_ratios.values())
        colors = []
        for k in names:
            if k in ["CPC", "R2"]: colors.append('#1f77b4') # Blue (Good=High)
            elif k in ["WAPE", "MRE"]: colors.append('#d62728') # Red (Bad=High)
            else: colors.append('gray')
        
        ax1.bar(names, vals, color=colors, alpha=0.8)
        ax1.set_title("Performance Scores (Ratios)")
        ax1.set_ylim(bottom=min(min(vals), 0) - 0.1)
        ax1.axhline(0, color='black', linewidth=0.8)
        ax1.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Text Labels
        for i, v in enumerate(vals):
            ax1.text(i, v + (0.02 if v >= 0 else -0.05), f"{v:.3f}", ha='center', fontweight='bold')

    # --- Plot Counts ---
    if group_counts:
        names = list(group_counts.keys())
        vals = list(group_counts.values())
        
        ax2.bar(names, vals, color='orange', alpha=0.8)
        ax2.set_title("Average Errors (Migrants)")
        ax2.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Text Labels
        for i, v in enumerate(vals):
            ax2.text(i, v, f"{v:,.0f}", ha='center', va='bottom', fontweight='bold')

    # --- Plot Surge Metrics ---
    if group_surge:
        names = list(group_surge.keys())
        vals = [float(v) for v in group_surge.values()]
        colors = ['#2ca02c' for _ in names]  # Green for surge metrics (higher better)
        
        ax3.bar(names, vals, color=colors, alpha=0.8)
        ax3.set_title("Surge Detection Metrics")
        low = min(vals + [0.0])
        high = max(vals + [1.0])
        span = max(high - low, 1.0)
        y_min = 0.0 if low >= 0 else low - 0.1 * span
        y_max = high + 0.1 * span
        ax3.set_ylim(y_min, y_max)
        ax3.axhline(0, color='black', linewidth=0.8)
        ax3.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Text Labels
        offset = 0.03 * span
        for i, v in enumerate(vals):
            y_text = v + offset if v >= 0 else v - offset
            va = 'bottom' if v >= 0 else 'top'
            ax3.text(i, y_text, f"{v:.3f}", ha='center', va=va, fontweight='bold')

    plt.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def plot_ensemble_sausage_comparisons(
    true_log, mean4, std4, mean5, std5,
    years, split_idx, node_labels, save_path
):
    """Plots the sausage chart strictly for the test years."""
    test_years = years[split_idx:]

    corridors = [
        ('CAN', 'USA', 'Peaceful / Stable Corridor'),
        ('SDN', 'DEU', 'Unstable / Crisis Corridor'),
        ('UKR', 'DEU', 'Ukraine Shock Corridor')
    ]
    node_to_idx = {str(l): i for i, l in enumerate(node_labels)}
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))

    for ax, (src, dst, title) in zip(axes, corridors):
        if src not in node_to_idx or dst not in node_to_idx:
            ax.text(0.5, 0.5, f"Missing Node {src} or {dst}", ha='center', fontsize=12)
            continue

        s, d = node_to_idx[src], node_to_idx[dst]

        y_true = true_log[split_idx:, s, d]
        m4, s4 = mean4[split_idx:, s, d], std4[split_idx:, s, d]
        m5, s5 = mean5[split_idx:, s, d], std5[split_idx:, s, d]

        ax.plot(test_years, y_true, 'k-', label='True Log Flow', linewidth=2, zorder=3)

        ax.plot(test_years, m4, 'b--', label='4-ML Ensemble (Mean)', linewidth=1.5)
        ax.fill_between(
            test_years,
            np.maximum(m4 - 1.88 * s4, 0),
            m4 + 1.88 * s4,
            color='blue',
            alpha=0.15,
            label='4-ML Disagreement'
        )

        ax.plot(test_years, m5, 'r:', label='5-Model (ML+GP) Ensemble', linewidth=2)
        ax.fill_between(
            test_years,
            np.maximum(m5 - 1.88 * s5, 0),
            m5 + 1.88 * s5,
            color='red',
            alpha=0.15,
            label='5-Model Disagreement'
        )

        ax.set_title(f"{title}: {src} $\\rightarrow$ {dst}", fontsize=14)
        ax.set_ylabel("Log Flow")
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(test_years)
        ax.set_xticklabels([str(y) for y in test_years])

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_corridors(
    true_log, mean5, std5, fusion_preds,
    years, split_idx, node_labels, save_path
):
    """Plots the Baseline Uncertainty against the deterministic Fusion point estimate."""
    test_years = years[split_idx:]
    
    corridors = [
        ('CAN', 'USA', 'Peaceful / Stable Corridor'),
        ('SDN', 'DEU', 'Unstable / Crisis Corridor'),
        ('UKR', 'DEU', 'Ukraine Shock Corridor')
    ]
    node_to_idx = {str(l): i for i, l in enumerate(node_labels)}
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))
    
    # Vibrant colors
    c_true = '#1a1a1a'       # Dark charcoal
    c_base = '#0072B2'       # Vibrant blue
    c_fusion = '#D55E00'     # Vibrant vermillion/orange
    
    for ax, (src, dst, title) in zip(axes, corridors):
        if src not in node_to_idx or dst not in node_to_idx:
            ax.text(0.5, 0.5, f"Missing Node {src} or {dst}", ha='center', va='center', fontsize=12)
            ax.set_axis_off()
            continue
            
        s, d = node_to_idx[src], node_to_idx[dst]
        
        y_true = true_log[split_idx:, s, d]
        m5, s5 = mean5[split_idx:, s, d], std5[split_idx:, s, d]
        f_pred = fusion_preds[split_idx:, s, d] 
        
        # Parliament of Baselines (The Uncertainty Envelope)
        ax.plot(test_years, m5, color=c_base, linestyle='--', label='Baseline Parliament (Mean)', linewidth=2, alpha=0.9)
        ax.fill_between(test_years, np.maximum(m5 - 1.88*s5, 0), m5 + 1.88*s5, 
                        color=c_base, alpha=0.15, label='Parliament Disagreement (97% Bounds)')

        # True Flow
        ax.plot(test_years, y_true, color=c_true, marker='o', label='True Flow', linewidth=2.5, markersize=6, zorder=4)

        # The Executive Decision (Attention Fusion)
        ax.plot(test_years, f_pred, color=c_fusion, marker='s', label='Attention Fusion (Point Estimate)', linewidth=2.5, markersize=6, zorder=5)
        
        ax.set_title(f"{title}: {src} $\\rightarrow$ {dst}", fontsize=15, fontweight='bold', pad=10)
        ax.set_ylabel("Migration Flow Volume\n(Log Scale)", fontsize=12, fontweight='bold')
        
        ax.legend(loc='upper left', fontsize=10, framealpha=0.9, edgecolor='gray') 
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(test_years)
        ax.set_xticklabels([str(y) for y in test_years], fontsize=11)
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_metric_comparison_bar(metrics_dict, save_path):
    """
    Plots a grid of bar charts comparing models across different metrics.
    Expects metrics_dict in format: 
    { 'Model_A': {'R2': 0.8, 'MAE': 400, 'Surge_Recall': 0.5...}, 'Model_B': {...} }
    """
    models = list(metrics_dict.keys())
    metrics = ['R2', 'CPC', 'MAE', 'WAPE', 'Surge_Precision', 'Surge_Recall']
    
    # Extract data for plotting
    plot_data = {m: [metrics_dict[model].get(m, 0) for model in models] for m in metrics}
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    # Vibrant palette scaled to the number of models
    colors = sns.color_palette("bright", n_colors=len(models))
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        vals = plot_data[metric]
        x_positions = np.arange(len(models))
        bars = ax.bar(x_positions, vals, color=colors, edgecolor='black', linewidth=1.2, alpha=0.85)
        
        ax.set_title(metric.replace('_', ' '), fontsize=14, fontweight='bold')
        ax.set_xticks(x_positions)
        ax.set_xticklabels(models, rotation=30, ha='right', fontsize=11)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Annotate bars with values
        for bar, val in zip(bars, vals):
            # Format nicely depending on scale
            label = f"{val:.3f}" if abs(val) < 5 else f"{val:.0f}"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                    label, ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_model_scatter_card(model_preds_dict, y_true, save_path):
    """
    Creates a grid of scatter plots (True vs Pred) for an arbitrary number of models.
    Expects model_preds_dict: {'Model Name': array_of_predictions}
    """
    models = list(model_preds_dict.keys())
    n_models = len(models)
    
    n_cols = 3
    n_rows = math.ceil(n_models / n_cols)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5))
    axes = np.atleast_1d(axes).flatten()
    
    colors = sns.color_palette("husl", n_colors=n_models)
    
    for i, model in enumerate(models):
        ax = axes[i]
        y_pred = model_preds_dict[model]
        
        sns.scatterplot(x=y_true, y=y_pred, alpha=0.2, ax=ax, s=15, color=colors[i], edgecolor=None)
        
        # Identity line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, alpha=0.7)
        
        ax.set_title(f"{model}", fontsize=14, fontweight='bold')
        ax.set_xlabel("True Flow")
        ax.set_ylabel("Predicted Flow")
        ax.grid(True, alpha=0.3)
        
    # Hide empty subplots if grid isn't perfectly filled
    for j in range(i + 1, len(axes)):
        axes[j].set_axis_off()
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    

def plot_shock_diagnostics_cards(
    model_shocks_dict,
    y_true_shock,
    save_dir,
    label="Shock",
    x_label="True Shock Residual",
    y_label="Predicted Shock Residual",
):
    """
    Generates 3 separate figure cards analyzing shock/surge performance.
    Expects model_shocks_dict: {'Model Name': array_of_shock_preds}
    save_dir: Directory path to save the 3 resulting plots.
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    models = list(model_shocks_dict.keys())
    n_models = len(models)
    n_cols = 3
    n_rows = math.ceil(n_models / n_cols)
    
    # Palette
    colors = sns.color_palette("Set2", n_colors=n_models)
    
    # -------------------------------------------------------------------------
    # CARD 1: Scatter (True Shock vs Pred Shock)
    # -------------------------------------------------------------------------
    fig1, axes1 = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5))
    axes1 = np.atleast_1d(axes1).flatten()
    
    for i, model in enumerate(models):
        y_pred = model_shocks_dict[model]
        ax = axes1[i]
        sns.scatterplot(x=y_true_shock, y=y_pred, alpha=0.2, ax=ax, s=15, color=colors[i], edgecolor=None)
        
        min_val = min(y_true_shock.min(), y_pred.min())
        max_val = max(y_true_shock.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.axhline(0, color='black', linewidth=1, alpha=0.5)
        ax.axvline(0, color='black', linewidth=1, alpha=0.5)
        
        ax.set_title(f"{model} ({label} Scatter)", fontsize=13, fontweight='bold')
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
        
    for j in range(i + 1, len(axes1)): axes1[j].set_axis_off()
    fig1.tight_layout(); fig1.savefig(f"{save_dir}/shock_scatter_card.png", dpi=300); plt.close(fig1)

    # -------------------------------------------------------------------------
    # CARD 2: Shock Distributions Overlay
    # -------------------------------------------------------------------------
    fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5))
    axes2 = np.atleast_1d(axes2).flatten()
    
    for i, model in enumerate(models):
        y_pred = model_shocks_dict[model]
        ax = axes2[i]
        
        sns.kdeplot(y_true_shock, fill=True, color='black', label=f'True {label}', ax=ax, alpha=0.3)
        sns.kdeplot(y_pred, fill=True, color=colors[i], label=f'Pred {label}', ax=ax, alpha=0.5)
        
        ax.set_title(f"{model} ({label} Distribution)", fontsize=13, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    for j in range(i + 1, len(axes2)): axes2[j].set_axis_off()
    fig2.tight_layout(); fig2.savefig(f"{save_dir}/shock_distribution_card.png", dpi=300); plt.close(fig2)

    # -------------------------------------------------------------------------
    # CARD 3: Directional Confusion (Did it correctly predict Up/Down?)
    # -------------------------------------------------------------------------
    fig3, axes3 = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5))
    axes3 = np.atleast_1d(axes3).flatten()
    
    true_bins = np.sign(y_true_shock)
    
    for i, model in enumerate(models):
        pred_bins = np.sign(model_shocks_dict[model])
        ax = axes3[i]
        
        mask_bins = (true_bins != 0) & (pred_bins != 0)
        if np.sum(mask_bins) > 0:
            cm = confusion_matrix(true_bins[mask_bins], pred_bins[mask_bins], labels=[-1, 1])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                        xticklabels=['Pred Down', 'Pred Up'], yticklabels=['True Down', 'True Up'], ax=ax)
            
        ax.set_title(f"{model} (Directional Signs)", fontsize=13, fontweight='bold')
        
    for j in range(i + 1, len(axes3)): axes3[j].set_axis_off()
    fig3.tight_layout(); fig3.savefig(f"{save_dir}/shock_confusion_card.png", dpi=300); plt.close(fig3)


def _safe_name(value) -> str:
    return str(value).replace(" ", "_").replace("/", "_")


def _plot_surge_quadrants(preds_by_model, true_values, save_dir, threshold, label):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for model, pred_values in preds_by_model.items():
        plot_shock_metrics(
            true_values,
            pred_values,
            f"{model} {label}",
            save_dir / f"{_safe_name(model)}_{_safe_name(label)}_quadrant.png",
            threshold=threshold,
        )


def save_all_evaluation_outputs(
    results_bundle,
    output_dir,
    models,
    focus_years=None,
    log_surge_threshold=0.35,
):
    """
    Master output function for unified evaluations.

    Saves:
    - root CSVs for all metrics/diagnostics/corridor metrics
    - per evaluation-set CSVs
    - per-set metric cards
    - global yearly comparison/scatter/surge plot cards
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = results_bundle["metrics"].copy()
    diagnostics = results_bundle["diagnostics"].copy()
    corridor_metrics = results_bundle["corridor_metrics"].copy()

    metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    diagnostics.to_csv(output_dir / "all_diagnostics.csv", index=False)
    if len(corridor_metrics) > 0:
        corridor_metrics.to_csv(output_dir / "corridor_metrics.csv", index=False)

    if len(metrics) == 0 or len(diagnostics) == 0:
        return

    for set_name in sorted(metrics["Eval_Set"].dropna().unique()):
        set_dir = output_dir / _safe_name(set_name)
        set_dir.mkdir(parents=True, exist_ok=True)

        set_metrics = metrics[metrics["Eval_Set"] == set_name]
        set_diag = diagnostics[diagnostics["Eval_Set"] == set_name]
        set_metrics.to_csv(set_dir / f"metrics_{_safe_name(set_name)}.csv", index=False)
        set_diag.to_csv(set_dir / f"diagnostics_{_safe_name(set_name)}.csv", index=False)

        year_rows = set_metrics[set_metrics["Aggregation"] == "Year"]
        for _, row in year_rows.iterrows():
            try:
                year = int(row["Year"])
                model = row["Model"]
                model_dir = set_dir / _safe_name(model)
                model_dir.mkdir(parents=True, exist_ok=True)
                plot_fold_metrics_grouped_with_shock(
                    row.to_dict(),
                    f"{model} {set_name} {year}",
                    model_dir / f"metrics_{year}.png",
                )
            except Exception:
                continue

    global_diag = diagnostics[diagnostics["Eval_Set"] == "Global"]
    global_metrics = metrics[
        (metrics["Eval_Set"] == "Global") & (metrics["Aggregation"] == "Year")
    ]
    if focus_years is None:
        focus_years = sorted(global_diag["Year"].dropna().unique())

    plots_dir = output_dir / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for year in focus_years:
        year_df = global_diag[global_diag["Year"] == year]
        if len(year_df) == 0:
            continue

        year_plot_dir = plots_dir / str(year)
        year_plot_dir.mkdir(parents=True, exist_ok=True)

        metric_rows = global_metrics[global_metrics["Year"] == year]
        metrics_for_bar = {
            row["Model"]: row.to_dict()
            for _, row in metric_rows.iterrows()
            if row["Model"] in models
        }
        if metrics_for_bar:
            plot_metric_comparison_bar(
                metrics_for_bar,
                year_plot_dir / f"Global_Metrics_Comparison_{year}.png",
            )

        flow_preds = {
            model: year_df[f"Pred_Flow_{model}"].values
            for model in models
            if f"Pred_Flow_{model}" in year_df
        }
        if flow_preds:
            plot_model_scatter_card(
                flow_preds,
                year_df["True_Flow"].values,
                year_plot_dir / f"Scatter_Flows_Card_{year}.png",
            )

        prev_log = (
            year_df["Prev_Log"].values
            if "Prev_Log" in year_df
            else np.log1p(year_df["Prev_Flow"].values)
        )
        true_log_surge = year_df["True_Log"].values - prev_log
        log_surge_preds = {
            model: year_df[f"Pred_Log_{model}"].values - prev_log
            for model in models
            if f"Pred_Log_{model}" in year_df
        }
        if log_surge_preds:
            surge_dir = year_plot_dir / "Surge"
            plot_shock_diagnostics_cards(
                log_surge_preds,
                true_log_surge,
                surge_dir,
                label="Surge",
                x_label="True Log-Delta Surge",
                y_label="Predicted Log-Delta Surge",
            )
            _plot_surge_quadrants(
                log_surge_preds,
                true_log_surge,
                surge_dir,
                log_surge_threshold,
                "Log-Delta Surge",
            )


# -----------------------------------------------------------------------------
# Ablation report summaries
# -----------------------------------------------------------------------------

ABLATION_MODEL_MAP = {
    "Caballero_Reina_GM_LARGE_Available": "GM-Large",
    "RF": "RF",
    "Attention Fusion Model (AuxMSE)": "Fusion (w/ baselines)",
    "Attention Fusion Model No Baselines (AuxMSE)": "Fusion (w/o baselines)",
    "Attention Fusion Model RF Distillation (AuxMSE)": "Fusion (rolling + RF distill)",
}

ABLATION_MAIN_MODEL_ORDER = ["GM-Large", "RF", "GGAE (best)", "Fusion (w/ baselines)"]
ABLATION_MODEL_ORDER = [
    "GM-Large",
    "GGAE (best)",
    "Fusion (w/ baselines)",
    "Fusion (w/o baselines)",
    "Fusion (rolling + RF distill)",
]
ABLATION_REGRESSION_METRICS = ["CPC", "R2", "WAPE"]
ABLATION_SURGE_METRICS = ["Surge_Precision", "Surge_Recall", "Surge_F1"]
ABLATION_TOTAL_MIGRANT_METRICS = [
    "Total_Migrants_Predicted",
    "Total_Migrants_Signed_Error",
    "Total_Migrants_Absolute_Error",
    "Total_Migrants_Signed_Percent_Error",
]


def _ablation_safe_name(value) -> str:
    return str(value).replace(" ", "_").replace("/", "_")


def _ordered_existing_models(data: pd.DataFrame, order: list[str]) -> list[str]:
    present = set(data["Model"].dropna().astype(str))
    return [model for model in order if model in present]


def _choose_best_ggae_variant(metrics: pd.DataFrame, requested_metric: str):
    """Select one Minakawa variant for compact cumulative ablation plots."""
    ggae = metrics[
        metrics["Model"].astype(str).str.startswith("Minakawa_GGAE")
    ].copy()
    if ggae.empty:
        return None, pd.DataFrame()

    metric_candidates = list(
        dict.fromkeys([requested_metric, "Log_RMSE", "RMSE", "WAPE", "MAE"])
    )
    metric = next(
        (
            candidate
            for candidate in metric_candidates
            if candidate in ggae.columns
            and pd.to_numeric(ggae[candidate], errors="coerce").notna().any()
        ),
        None,
    )
    if metric is None:
        return None, pd.DataFrame()

    global_all = ggae[
        (ggae["Eval_Set"].astype(str) == "Global")
        & (ggae["Aggregation"].astype(str) == "All")
    ]
    pool = global_all if not global_all.empty else ggae
    scope = "Global / All" if not global_all.empty else "all available GGAE rows"
    pool = pool.copy()
    pool[metric] = pd.to_numeric(pool[metric], errors="coerce")
    pool = pool.dropna(subset=[metric])
    if pool.empty:
        return None, pd.DataFrame()

    selection = (
        pool.groupby("Model", as_index=False)
        .agg(criterion_value=(metric, "mean"), observations=(metric, "count"))
        .sort_values(["criterion_value", "Model"])
        .reset_index(drop=True)
    )
    selection.insert(0, "rank", range(1, len(selection) + 1))
    selection["criterion_metric"] = metric
    selection["selection_scope"] = scope
    selection["selected"] = selection["rank"] == 1
    return str(selection.iloc[0]["Model"]), selection


def _prepare_ablation_plot_data(
    metrics: pd.DataFrame,
    best_ggae: str | None,
    years: list[int],
) -> pd.DataFrame:
    model_map = dict(ABLATION_MODEL_MAP)
    if best_ggae is not None:
        model_map[best_ggae] = "GGAE (best)"

    data = metrics.copy()
    data = data[data["Aggregation"].astype(str) == "Year"].copy()
    data["Raw_Model"] = data["Model"].astype(str)
    data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
    data = data[data["Year"].isin(years)]
    data = data[data["Raw_Model"].isin(model_map)]
    data["Year"] = data["Year"].astype(int)
    data["Model"] = data["Raw_Model"].map(model_map)
    return data.drop_duplicates(
        subset=["Model", "Eval_Set", "Aggregation", "Year"], keep="first"
    ).reset_index(drop=True)


def _draw_ablation_metric_bars(
    data: pd.DataFrame,
    metric: str,
    models: list[str],
    title: str,
    path: Path,
    years: list[int],
):
    plot_data = data[data["Model"].isin(models)].copy()
    if plot_data.empty or metric not in plot_data.columns:
        return

    plot_data[metric] = pd.to_numeric(plot_data[metric], errors="coerce")
    plot_data = plot_data.dropna(subset=[metric])
    if plot_data.empty:
        return

    plot_data["Model"] = pd.Categorical(
        plot_data["Model"], categories=models, ordered=True
    )
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=plot_data,
        x="Year",
        y=metric,
        hue="Model",
        hue_order=models,
        palette="tab10",
        errorbar=None,
    )
    if metric.startswith("Total_Migrants_Signed"):
        ax.axhline(0, color="black", linewidth=1, linestyle="--")
    for idx, year in enumerate(years):
        if year in {2021, 2023}:
            ax.axvspan(idx - 0.5, idx + 0.5, color="gray", alpha=0.2, zorder=0)
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def write_metric_inventory(metrics: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Replace the old ad-hoc result check with a reproducible CSV inventory."""
    rows = []
    for column in ("Model", "Year", "Eval_Set"):
        if column not in metrics:
            continue
        values = sorted(metrics[column].dropna().astype(str).unique())
        rows.extend({"Category": column, "Value": value} for value in values)

    inventory = pd.DataFrame(rows, columns=["Category", "Value"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(output_path, index=False)
    for category in ("Model", "Year", "Eval_Set"):
        values = inventory.loc[inventory["Category"] == category, "Value"].tolist()
        if values:
            print(f"[Ablation] {category}s: {values}")
    return inventory


def write_total_migrant_summary(metrics: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write the per-year total-migrant report used for overshoot diagnostics."""
    columns = [
        "Eval_Set",
        "Aggregation",
        "Year",
        "Model",
        "Total_Migrants_True",
        "Total_Migrants_Predicted",
        "Total_Migrants_Signed_Error",
        "Total_Migrants_Absolute_Error",
        "Total_Migrants_Signed_Percent_Error",
        "Total_Migrants_Direction",
    ]
    available = [column for column in columns if column in metrics.columns]
    summary = metrics[metrics["Aggregation"].astype(str) == "Year"][available].copy()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary


def save_ablation_report_plots(
    metrics: pd.DataFrame,
    output_dir: Path,
    years: list[int],
    best_ggae_metric: str = "Log_RMSE",
) -> dict[str, object]:
    """Generate cumulative ablation plots directly from the in-memory metrics."""
    output_dir = Path(output_dir)
    plots_dir = output_dir / "Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    best_ggae, selection = _choose_best_ggae_variant(metrics, best_ggae_metric)
    if not selection.empty:
        selection.to_csv(plots_dir / "best_ggae_selection.csv", index=False)
        print(
            "[Ablation] Selected GGAE variant: "
            f"{best_ggae} by {selection.iloc[0]['criterion_metric']} "
            f"({selection.iloc[0]['selection_scope']})"
        )

    years = sorted(int(year) for year in years)
    plot_data = _prepare_ablation_plot_data(metrics, best_ggae, years)
    plot_data.to_csv(plots_dir / "ablation_plot_data.csv", index=False)

    metric_groups = (
        ABLATION_REGRESSION_METRICS,
        ABLATION_SURGE_METRICS,
        ABLATION_TOTAL_MIGRANT_METRICS,
    )
    for eval_set in sorted(plot_data["Eval_Set"].dropna().astype(str).unique()):
        set_dir = plots_dir / _ablation_safe_name(eval_set)
        set_dir.mkdir(parents=True, exist_ok=True)
        set_data = plot_data[plot_data["Eval_Set"].astype(str) == eval_set]
        main_models = _ordered_existing_models(set_data, ABLATION_MAIN_MODEL_ORDER)
        ablation_models = _ordered_existing_models(set_data, ABLATION_MODEL_ORDER)

        for metrics_group in metric_groups:
            for metric in metrics_group:
                _draw_ablation_metric_bars(
                    set_data,
                    metric,
                    main_models,
                    f"{metric} - {eval_set} (Main Models)",
                    set_dir / f"{metric}_main.png",
                    years,
                )
                _draw_ablation_metric_bars(
                    set_data,
                    metric,
                    ablation_models,
                    f"{metric} - {eval_set} (Ablation)",
                    set_dir / f"{metric}_ablation.png",
                    years,
                )

    return {
        "plots_dir": plots_dir,
        "best_ggae": best_ggae,
        "selection": selection,
        "plot_data": plot_data,
    }
