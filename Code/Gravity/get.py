"""
Gravity/get.py
----------------------
Centralized Data Access for the Gravity Bridge.
Responsibilities:
1. Load Raw Data for Nodes and Edges (Gravity, Conflict, Culture).
2. Apply Leakage-Free Imputation and Feature Engineering.
3. Provide clean DataFrames for analysis and model input.
"""



import pandas as pd
import numpy as np
import re
from pathlib import Path
from project_paths import DATA_DIR, GRAVITY_CSV_DIR, GRAPH_DATA_DIR

BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = GRAVITY_CSV_DIR
OECD_STOCKS_PATH = DATA_DIR / "OECD_Stocks.csv"
_OECD_STOCKS_CACHE = None

# --- RUNTIME MAPPING ADAPTER ---
# Used only if node_labels are somehow NOT ISO3 codes.
# Since Dataset C is ISO3-based, this is mostly a fallback or for display.
RUNTIME_ADAPTER = {
    # Add manual overrides here if you find specific ISO mismatches
    # e.g., "ROM": "ROU", "ZAR": "COD"
}


def _read_graph_year_bounds(graph_data_dir: Path):
    """Read dataset year bounds from Graph_data metadata, with safe fallbacks."""
    meta_path = graph_data_dir / "dataset_metadata.txt"
    start_year = 1995
    end_year = None

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if line.startswith("START_YEAR="):
                    start_year = int(line.split("=", 1)[1])
                elif line.startswith("END_YEAR="):
                    end_year = int(line.split("=", 1)[1])

    return start_year, end_year

def get_gravity_data(
    countries=None, 
    features=None, 
    year=None,
    fallback_download=False
):
    """
    Retrieves Dynamic Economic Features (GDP, Pop, etc.) from Dataset C.
    """
    filename = "gravity_dataset_C_annual.csv"
    file_path = CSV_DIR / filename
    
    # 1. Check existence / Fallback
    if not file_path.exists():
        if fallback_download:
            print(f"[Gravity Bridge] {filename} not found. Attempting download...")
            from .downloader import run_downloader

            run_downloader(
                fetch_wb=True,
                fetch_culture=False,
                apply_pwt=True,
                augment_health=True,
                audit_missing=True,
            )
            if not file_path.exists():
                return None
        else:
            return None
            
    # 2. Load Data
    df = pd.read_csv(file_path)
    
    # 3. Filter by Year
    if year is not None:
        if isinstance(year, int):
            df = df[df['year'] == year]
        elif isinstance(year, list):
            df = df[df['year'].isin(year)]
            
    # 4. Filter by Country (ISO3)
    if countries is not None:
        # We assume countries are ISO3 codes
        df.set_index('iso3', inplace=True)
        df = df.reindex(countries)
        # CRITICAL FIX: Reset index so 'iso3' becomes a column again
        # This prevents the KeyError later when we try to select ['iso3', 'year']
        df.reset_index(inplace=True)
        df.rename(columns={'index': 'iso3'}, inplace=True) # Safety if index name was lost
            
    # 5. Filter by Features
    if features is not None:
        all_cols = df.columns.tolist()
        keep_cols = {'iso3', 'year'}
        
        if isinstance(features, str):
            for c in all_cols:
                if re.search(features, c):
                    keep_cols.add(c)
        elif isinstance(features, list):
            for f in features:
                if f in all_cols:
                    keep_cols.add(f)
        
        final_cols = ['iso3', 'year'] + [c for c in sorted(list(keep_cols)) if c not in ('iso3', 'year')]
        
        # Ensure columns exist (handle reindexing NaNs)
        existing_cols = [c for c in final_cols if c in df.columns]
        df = df[existing_cols]

    return df

def get_geo_matrix(countries=None):
    """
    Returns the static distance/contiguity dataframe.
    """
    file_path = CSV_DIR / "gravity_geo_matrix.csv"
    
    if not file_path.exists():
        print("[Gravity Bridge] Geo matrix not found. Run downloader.")
        return None
        
    df = pd.read_csv(file_path)
    
    # Filter if specific country list provided
    if countries is not None:
        df = df[
            df['source_iso'].isin(countries) & 
            df['target_iso'].isin(countries)
        ]
    return df

def get_node_culture(node_labels, year):
    """
    Returns a [N, F] matrix of Cultural Identity (Religion) for the Encoder.
    Aligns rows exactly to 'node_labels'.
    """
    file_path = CSV_DIR / "gravity_culture_religion.csv"
    if not file_path.exists():
        print(f"[Gravity] Warning: Culture data {file_path} missing. Returning Zeros.")
        return np.zeros((len(node_labels), 6), dtype=np.float32)
        
    df = pd.read_csv(file_path)
    df = df[df['year'] == year]
    
    # Determine feature columns (exclude keys)
    rel_cols = [c for c in df.columns if c not in ['iso3', 'year']]
    feature_dim = len(rel_cols)
    
    # Reindex to ensure strict alignment with node_labels
    df = df.set_index('iso3')
    
    # Reindex forces NaN where label is missing, we fill with 0
    # This handles the "missing 44 countries" gracefully
    aligned_df = df.reindex(node_labels, fill_value=0.0)
    
    # Return as float32 array
    # Note: If a country was missing, all cols are NaN (or 0.0 if fill_value worked on cols)
    # Reindex fill_value works if the index didn't exist.
    # But let's be safe and fillna again.
    aligned_df = aligned_df[rel_cols].fillna(0.0)
    
    return aligned_df.values.astype(np.float32)

def get_static_distance_matrix(node_labels):
    """Return the geo distance channel without opening policy/culture files."""
    labels = tuple(str(value) for value in node_labels)
    matrix = np.full((len(labels), len(labels)), 20000.0, dtype=np.float32)
    path = CSV_DIR / "gravity_geo_matrix.csv"
    if not path.exists():
        return matrix
    frame = pd.read_csv(path)
    frame = frame[
        frame["source_iso"].isin(labels) & frame["target_iso"].isin(labels)
    ]
    distance = frame.pivot(index="source_iso", columns="target_iso", values="distance_km")
    # Preserve the established Minakawa distance semantics: pairs absent from
    # the geo table retain the 20,000 km sentinel, while an explicitly present
    # but missing distance is later finite-filled to zero before log1p/log.
    # Filling both cases with 20,000 changes the historical paper/GGAE inputs.
    matrix = distance.reindex(index=labels, columns=labels, fill_value=20000.0).to_numpy(dtype=np.float32)
    return matrix


def get_dyadic_resistance(node_labels, year, *, include_policy=True):
    """
    Returns a [N, N, F] tensor of Resistance/Friction for the Decoder.
    Channels: [Distance, Border, Lang, Colony, Visa]
    """
    N = len(node_labels)
    # Create an index mapping for fast verification if needed, 
    # but pandas pivot is efficient enough.
    
    # Initialize Tensor (Default values)
    # Distance defaults to high (20,000km), others to 0
    tensor = np.zeros((N, N, 5), dtype=np.float32)
    tensor[:, :, 0] = 20000.0 # Default max distance
    
    # --- 1. Static Geo (Dist, Border) ---
    path_geo = CSV_DIR / "gravity_geo_matrix.csv"
    if path_geo.exists():
        df = pd.read_csv(path_geo)
        # Filter strictly to our universe
        df = df[df['source_iso'].isin(node_labels) & df['target_iso'].isin(node_labels)]
        
        # Pivot to create adjacency matrices (N x N)
        # We assume the dataframe covers all pairs. If not, missing pairs keep default values.
        
        # Distance
        dist_mat = df.pivot(index='source_iso', columns='target_iso', values='distance_km')
        dist_mat = dist_mat.reindex(index=node_labels, columns=node_labels, fill_value=20000.0)
        tensor[:, :, 0] = dist_mat.values
        
        # Border
        bord_mat = df.pivot(index='source_iso', columns='target_iso', values='contiguity')
        bord_mat = bord_mat.reindex(index=node_labels, columns=node_labels, fill_value=0.0)
        tensor[:, :, 1] = bord_mat.values

    # --- 2. Static Culture (Lang, Colony) ---
    path_res = CSV_DIR / "gravity_resistance_static.csv"
    if path_res.exists():
        df = pd.read_csv(path_res)
        df = df[df['source_iso'].isin(node_labels) & df['target_iso'].isin(node_labels)]
        
        # Language
        lang_mat = df.pivot(index='source_iso', columns='target_iso', values='comlang_off')
        lang_mat = lang_mat.reindex(index=node_labels, columns=node_labels, fill_value=0.0)
        tensor[:, :, 2] = lang_mat.values
        
        # Colony
        col_mat = df.pivot(index='source_iso', columns='target_iso', values='colony')
        col_mat = col_mat.reindex(index=node_labels, columns=node_labels, fill_value=0.0)
        tensor[:, :, 3] = col_mat.values

    # --- 3. Dynamic Policy (Visa) ---
    path_pol = CSV_DIR / "gravity_policy_dynamic.csv"
    if include_policy and path_pol.exists():
        df = pd.read_csv(path_pol)
        df = df[df['year'] == year] # Filter Year
        df = df[df['source_iso'].isin(node_labels) & df['target_iso'].isin(node_labels)]
        
        # Visa
        visa_mat = df.pivot(index='source_iso', columns='target_iso', values='visa')
        visa_mat = visa_mat.reindex(index=node_labels, columns=node_labels, fill_value=0.0).fillna(0.0) # Assume 0 if missing (no restriction or unknown)
        tensor[:, :, 4] = visa_mat.values
    
    return tensor


def _load_oecd_stock_totals():
    """Load and cache raw total foreign-born stocks as a wide table."""
    global _OECD_STOCKS_CACHE
    if _OECD_STOCKS_CACHE is not None:
        return _OECD_STOCKS_CACHE

    cols = ["REF_AREA", "BIRTH_COUNTRY", "SEX", "TIME_PERIOD", "OBS_VALUE"]
    if not OECD_STOCKS_PATH.exists():
        _OECD_STOCKS_CACHE = pd.DataFrame()
        return _OECD_STOCKS_CACHE

    df = pd.read_csv(OECD_STOCKS_PATH, usecols=cols)
    df = df[df["SEX"] == "_T"].copy()
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce").fillna(0.0)
    df = df.rename(
        columns={
            "BIRTH_COUNTRY": "origin_iso",
            "REF_AREA": "dest_iso",
            "TIME_PERIOD": "year",
            "OBS_VALUE": "stock",
        }
    )
    df = df[["origin_iso", "dest_iso", "year", "stock"]]
    df = df.groupby(["origin_iso", "dest_iso", "year"], as_index=False)["stock"].sum()

    wide = df.pivot(index=["origin_iso", "dest_iso"], columns="year", values="stock")
    years = list(range(int(df["year"].min()), int(df["year"].max()) + 1))
    _OECD_STOCKS_CACHE = wide.reindex(columns=years)
    return _OECD_STOCKS_CACHE


def get_migration_stock_matrix(node_labels, year, as_of_year=None, allow_leading_backfill=False):
    """
    Returns a [N, N] matrix of foreign-born migrant stocks.

    OECD stock orientation is destination/residence country in REF_AREA and
    origin/birth country in BIRTH_COUNTRY, so the returned matrix is
    [origin, destination] to match the migration-flow adjacency convention.

    Imputation is performed as of ``as_of_year``. By default ``as_of_year=year``,
    so the returned feature for year y never uses stock observations after y.
    Interior short gaps up to 3 years are linearly interpolated only when both
    endpoints are already observed by ``as_of_year``; trailing gaps are forward
    filled; total ghosts are zero. Leading back-fill is disabled for model features
    because it would use future stock observations for early years.
    """
    labels = np.array([str(n) for n in node_labels])
    wide = _load_oecd_stock_totals()
    if wide.empty:
        return np.zeros((len(labels), len(labels)), dtype=np.float32)

    year = int(year)
    as_of_year = year if as_of_year is None else int(as_of_year)
    first_year = int(min(wide.columns))
    cutoff_year = min(year, as_of_year)
    if cutoff_year < first_year:
        return np.zeros((len(labels), len(labels)), dtype=np.float32)

    hist_years = list(range(first_year, year + 1))
    hist = wide.reindex(columns=hist_years)
    future_cols = [c for c in hist.columns if int(c) > cutoff_year]
    if future_cols:
        hist.loc[:, future_cols] = np.nan

    hist = hist.interpolate(axis=1, limit=3, limit_area="inside").ffill(axis=1)
    if allow_leading_backfill:
        hist = hist.bfill(axis=1)
    hist = hist.fillna(0.0)

    stock_year = hist[year] if year in hist.columns else pd.Series(0.0, index=hist.index)
    mat = stock_year.unstack("dest_iso")
    mat = mat.reindex(index=labels, columns=labels, fill_value=0.0)
    mat = mat.fillna(0.0)
    return mat.values.astype(np.float32)


def get_conflict_data():
    """
    Retrieves the UCDP Conflict Data (Country-Year) using the dedicated loader.
    Bridge function for the main pipeline.
    
    Args:
        graph_data_dir (Path): Path object pointing to Graph_data folder.
        
    Returns:
        pd.DataFrame: [iso3, year, total_deaths, conflict_deaths_log, is_conflict, is_war]
                      or None if file missing.
    """
    # Import locally to avoid circular dependencies if any
    try:
        from .conflict_loader import load_organized_violence
    except ImportError:
        # Fallback if running as script from root
        from Gravity.conflict_loader import load_organized_violence

    return load_organized_violence()


def get_analysis_data(year: int):
    """
    Unified Data Fetcher for Statistical Analysis.
    Returns RAW node and edge features for a specific year, filtered by the valid edge mask.
    
    Args:
        year (int): Target year (e.g., 2005).
        
    Returns:
        df_nodes (pd.DataFrame): Index=iso3. Columns=[GDP, Pop, Conflict, etc.]
        df_edges (pd.DataFrame): Index=(source, target). Columns=[Flow, Distance, Visa, etc.]
    """
    import numpy as np
    
    # 1. Load Structural Metadata (Relative Paths)
    # Graph_data is sibling to Gravity, so ../Graph_data
    graph_data_dir = GRAPH_DATA_DIR
    
    labels_path = graph_data_dir / "node_labels.npy"
    mask_path = graph_data_dir / "valid_edge_mask.npy"
    adj_path = graph_data_dir / "adj_matrices.npy"
    
    if not (labels_path.exists() and mask_path.exists() and adj_path.exists()):
        print(f"[Error] Missing graph structure files in {graph_data_dir}")
        return None, None

    # Load NPY files
    node_labels = np.load(labels_path, allow_pickle=True)
    # Ensure strings
    node_labels = np.array([str(n) for n in node_labels])
    
    valid_mask = np.load(mask_path) # [N, N] bool
    
    # Load flows for the requested year using the dataset metadata bounds.
    start_year, metadata_end_year = _read_graph_year_bounds(graph_data_dir)
    t_idx = year - start_year
    all_adjs = np.load(adj_path) # [T, N, N]

    inferred_end_year = start_year + len(all_adjs) - 1
    max_year = metadata_end_year if metadata_end_year is not None else inferred_end_year

    if t_idx < 0 or t_idx >= len(all_adjs):
        print(
            f"[Error] Year {year} out of bounds for adjacency matrix "
            f"({start_year}-{max_year})"
        )
        return None, None

    w_mat = all_adjs[t_idx] # [N, N] flows
    
    # -------------------------------------------------------
    # 2. Build Node DataFrame (Gravity + Conflict + Culture)
    # -------------------------------------------------------
    # A. Economic (Gravity)
    df_grav = get_gravity_data(year=year, fallback_download=False)
    if df_grav is None: 
        print("[Warning] Gravity data missing.")
        df_grav = pd.DataFrame(columns=['iso3'])
    
    # B. Conflict
    # load_organized_violence returns a long df with 'year' column
    df_conf_long = get_conflict_data() 
    if df_conf_long is not None:
        df_conf = df_conf_long[df_conf_long['year'] == year].copy()
    else:
        df_conf = pd.DataFrame(columns=['iso3'])
        
    # C. Culture (Religion)
    # get_node_culture returns a numpy array aligned to node_labels
    # We'll fetch it and wrap it in DF for easier merge
    # Note: get_node_culture handles missing files internally by returning zeros
    cult_arr = get_node_culture(node_labels, year) 
    # We assume the columns are: [Christian, Judaism, Muslim, Hindu, Buddhist, NonRel]
    cult_cols = ['pct_christian', 'pct_judaism', 'pct_muslim', 'pct_hindu', 'pct_buddhist', 'pct_nonrelig']
    df_cult = pd.DataFrame(cult_arr, index=node_labels, columns=cult_cols)
    df_cult.index.name = 'iso3'
    df_cult.reset_index(inplace=True)

    # MERGE NODES
    # Start with master node list to ensure we have all countries even if data missing
    df_nodes = pd.DataFrame({'iso3': node_labels})
    
    df_nodes = df_nodes.merge(df_grav, on='iso3', how='left')
    df_nodes = df_nodes.merge(df_conf, on='iso3', how='left')
    df_nodes = df_nodes.merge(df_cult, on='iso3', how='left')
    
    # Cleanup duplicate 'year' cols from merges
    cols = [c for c in df_nodes.columns if not c.startswith('year_')]
    df_nodes = df_nodes[cols]
    if 'year' in df_nodes.columns:
        df_nodes = df_nodes.drop(columns=['year']) # redundant
        
    df_nodes.set_index('iso3', inplace=True)

    # -------------------------------------------------------
    # 3. Build Edge DataFrame (Flows + Resistance)
    # -------------------------------------------------------
    # get_dyadic_resistance returns [N, N, 5] tensor aligned to node_labels
    # Channels: [Distance, Border, Lang, Colony, Visa]
    res_tensor = get_dyadic_resistance(node_labels, year)
    
    # We only want Valid Corridors (where mask is True)
    # Get indices of valid edges
    rows, cols = np.where(valid_mask)
    
    source_isos = node_labels[rows]
    target_isos = node_labels[cols]
    
    # Extract values using advanced indexing
    flows = w_mat[rows, cols]
    
    dists = res_tensor[rows, cols, 0]
    borders = res_tensor[rows, cols, 1]
    langs = res_tensor[rows, cols, 2]
    colonies = res_tensor[rows, cols, 3]
    visas = res_tensor[rows, cols, 4]
    stocks = get_migration_stock_matrix(node_labels, year)[rows, cols]
    
    df_edges = pd.DataFrame({
        'source_iso': source_isos,
        'target_iso': target_isos,
        'flow': flows,
        'dist': dists,
        'contig': borders,
        'comlang_off': langs,
        'colony': colonies,
        'visa': visas,
        'migrant_stock': stocks
    })
    
    # Set MultiIndex
    df_edges.set_index(['source_iso', 'target_iso'], inplace=True)
    
    #print(f"[Analysis] Extracted {len(df_nodes)} Nodes and {len(df_edges)} Valid Edges for Year {year}.")
    return df_nodes, df_edges

# --- CONFIGURATION ---

# 1. THE KILL LIST (Redundant/Sparse features to drop)
# Note: 'Trade_Perc_GDP' is EXCLUDED from this list (i.e., we keep it).
COLS_TO_DROP = [
    'School_Enrollment_Sec', 
    'Avg_Income_per_Capita', 
    'Remittances_Perc_GDP', 
    'Price_Level_Ratio', 
    'GNI', 
    'Labor_Force_Total',
    'GDP_Growth_Rate', 
    'Life_Expectancy', 
    'Pop_Density'
]

# 2. PEACE ASSUMPTION (Missing = 0 Deaths)
CONFLICT_COLS = [
    'total_deaths', 'sb_deaths', 'ns_deaths', 'os_deaths',
    'is_conflict', 'is_war', 
    'conflict_deaths_log', 'sb_deaths_log', 'ns_deaths_log', 'os_deaths_log'
]

# 3. LOG-TRANSFORM CANDIDATES (Skewed Raw Features)
# We log these for the final output to help the model handle the "fat tails" we found.
LOG_CANDIDATES = [
    'GDP_per_capita', 
    'Population', 
    'dist', 
    'total_deaths'
]

def _impute_nodes_step(df_nodes, year):
    """
    Internal helper: Cleans and Imputes a single-year node dataframe.
    """
    df_clean = df_nodes.copy()
    
    # 1. Drop the Kill List
    existing_drops = [c for c in COLS_TO_DROP if c in df_clean.columns]
    df_clean.drop(columns=existing_drops, inplace=True)
    
    # 2. Peace Assumption (Fill NAs with 0 for conflict)
    existing_conf = [c for c in CONFLICT_COLS if c in df_clean.columns]
    df_clean[existing_conf] = df_clean[existing_conf].fillna(0)
    
    # 3. Identify Imputation Targets
    # Numeric cols that are not excluded keys
    numeric_cols = df_clean.select_dtypes(include=np.number).columns.tolist()
    exclude = ['year'] + existing_conf + [c for c in df_clean.columns if 'pct_' in c]
    impute_cols = [c for c in numeric_cols if c not in exclude]
    
    # 4. Cross-Sectional Imputation (Global Median/Mean)
    # Since we only have one year loaded, we cannot do time-series interpolation.
    # We rely on the robustness of the Global Median for this year.
    for col in impute_cols:
        if col not in df_clean.columns: continue
        
        if df_clean[col].isna().sum() > 0:
            # Fill with Global Median for this specific year
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            
            # Fallback: If Median is NaN (empty year?), fill with 0 or safe default
            df_clean[col] = df_clean[col].fillna(0)
            
    return df_clean

def _engineer_features_step(df_nodes, df_edges):
    """
    Internal helper: Computes Physics Interaction Features.
    """
    # 1. Merge Nodes onto Edges (Source _i & Target _j)
    # -------------------------------------------------
    # Ensure indices are columns for merging
    nodes_reset = df_nodes.reset_index() # 'iso3' becomes a column
    
    # Merge Source
    df_master = df_edges.reset_index().merge(
        nodes_reset, 
        left_on='source_iso', 
        right_on='iso3', 
        how='left'
    ).drop(columns=['iso3'])
    
    # Merge Target
    df_master = df_master.merge(
        nodes_reset, 
        left_on='target_iso', 
        right_on='iso3', 
        how='left', 
        suffixes=('_i', '_j')
    )
    
    # 2. Compute Interactions (The Physics)
    # -------------------------------------
    
    # A. Gravity Differentials (Push/Pull)
    # Wealth Gap: Log(GDP_j) - Log(GDP_i)
    df_master['feat_income_gap'] = np.log1p(df_master['GDP_per_capita_j']) - np.log1p(df_master['GDP_per_capita_i'])
    
    # Safety Gradient: Log(Deaths_i) - Log(Deaths_j)
    # Calculate Total Deaths if not pre-calculated
    for suffix in ['_i', '_j']:
        col_name = f'total_deaths{suffix}'
        if col_name not in df_master.columns:
            # Try to sum components if available
            comps = [f'sb_deaths{suffix}', f'ns_deaths{suffix}', f'os_deaths{suffix}']
            valid = [c for c in comps if c in df_master.columns]
            df_master[col_name] = df_master[valid].sum(axis=1) if valid else 0

    df_master['feat_safety_gap'] = np.log1p(df_master['total_deaths_i']) - np.log1p(df_master['total_deaths_j'])

    # Urban Gap
    if 'Urban_Pop_Perc_i' in df_master.columns:
        df_master['feat_urban_delta'] = df_master['Urban_Pop_Perc_j'] - df_master['Urban_Pop_Perc_i']

    # Opportunity Gap (Unemployment)
    if 'Unemployment_i' in df_master.columns:
        df_master['feat_opp_gap'] = (100 - df_master['Unemployment_j']) - (100 - df_master['Unemployment_i'])

    # B. Compound Risk (Multipliers)
    # Misery Index
    if 'Inflation_i' in df_master.columns and 'Unemployment_i' in df_master.columns:
        df_master['feat_misery_i'] = df_master['Inflation_i'] * df_master['Unemployment_i']
        
    # Youth Bulge
    if 'Population_Growth_i' in df_master.columns and 'Unemployment_i' in df_master.columns:
        df_master['feat_youth_bulge_i'] = df_master['Population_Growth_i'] * df_master['Unemployment_i']

    # Conflict Trap
    df_master['feat_conflict_trap_i'] = np.log1p(df_master['total_deaths_i']) / (np.log1p(df_master['GDP_per_capita_i']) + 1e-5)

    # C. Facilitators
    # Open Border
    if 'visa' in df_master.columns:
        df_master['feat_open_border'] = df_master['contig'] * (1 - df_master['visa'])
    else:
        df_master['feat_open_border'] = df_master['contig']

    # Colonial Bridge
    if 'colony' in df_master.columns and 'comlang_off' in df_master.columns:
        df_master['feat_postcol_path'] = df_master['colony'] * df_master['comlang_off']

    # Trade Openness (Resurrected Feature)
    if 'Trade_Perc_GDP_i' in df_master.columns:
        df_master['feat_trade_openness_i'] = np.log1p(df_master['Trade_Perc_GDP_i'])

    # Religious Proximity
    rel_bases = ['pct_christian', 'pct_muslim', 'pct_no_rel', 'pct_hindu', 'pct_buddhist', 'pct_judaism']
    diff_sum = 0
    found_rel = False
    for base in rel_bases:
        c_i, c_j = f"{base}_i", f"{base}_j"
        if c_i in df_master.columns and c_j in df_master.columns:
            diff_sum += np.abs(df_master[c_i] - df_master[c_j])
            found_rel = True
            
    if found_rel:
        df_master['feat_religious_proximity'] = 1 - (diff_sum / 2.0)
    else:
        df_master['feat_religious_proximity'] = 0.5 # Default neutral

    # D. Network Effects (Regional)
    # Group by Source to find its contiguous neighbors
    neighbors = df_master[df_master['contig'] == 1].copy()
    if not neighbors.empty:
        regional_stats = neighbors.groupby('source_iso').agg({
            'total_deaths_j': lambda x: np.mean(np.log1p(x)),
            'GDP_per_capita_j': lambda x: np.mean(np.log1p(x))
        }).reset_index().rename(columns={
            'total_deaths_j': 'feat_regional_unrest',
            'GDP_per_capita_j': 'feat_regional_wealth'
        })
        
        df_master = df_master.merge(regional_stats, on='source_iso', how='left')
        df_master[['feat_regional_unrest', 'feat_regional_wealth']] = df_master[['feat_regional_unrest', 'feat_regional_wealth']].fillna(0)
    else:
        df_master['feat_regional_unrest'] = 0
        df_master['feat_regional_wealth'] = 0
        
    return df_master

def get_model_ready_data(year: int):
    """
    MASTER FUNCTION: Load -> Impute -> Engineer -> Return.
    
    Returns:
        pd.DataFrame: A single DataFrame containing targets (flow), 
                      raw features, and engineered interactions.
                      Index: (source_iso, target_iso)
    """
    # 1. Load Raw Data (Using existing infrastructure)
    df_nodes_raw, df_edges_raw = get_analysis_data(year)
    
    if df_nodes_raw is None or df_edges_raw is None:
        return None

    # 2. Impute Nodes (Smart Pipeline)
    df_nodes_imp = _impute_nodes_step(df_nodes_raw, year)
    
    # 3. Engineer Interactions (Physics)
    df_final = _engineer_features_step(df_nodes_imp, df_edges_raw)
    
    # 4. Final Cleanup
    # Ensure year is present
    if 'year' not in df_final.columns:
        df_final['year'] = year
        
    # Re-index to be safe
    if 'source_iso' in df_final.columns and 'target_iso' in df_final.columns:
        df_final.set_index(['source_iso', 'target_iso'], inplace=True)
        
    # 5. Log-Transform Skewed Raw Features (Optional but recommended)
    # We apply log1p to specific raw columns if they exist, 
    # creating new columns 'log_Feature' to preserve original data.
    for col in LOG_CANDIDATES:
        col_i = f"{col}_i"
        col_j = f"{col}_j"
        
        if col_i in df_final.columns:
            df_final[f'log_{col}_i'] = np.log1p(df_final[col_i])
        if col_j in df_final.columns:
            df_final[f'log_{col}_j'] = np.log1p(df_final[col_j])
            
    # Filter: Return ONLY what we need?
    # For now, we return everything generated. 
    # The Model Training pipeline can select specific columns.
    
    return df_final
