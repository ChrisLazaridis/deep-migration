"""
Gravity/downloader.py
Includes:
1. World Bank Economic Indicators (Dynamic Economic Size)
2. World Religion Data (Dynamic Cultural Identity)
3. CEPII Geo-Distance (Static Resistance)
4. DEMIG VISA (Dynamic Policy Barriers)
Each dataset is processed to align with our internal ISO3 standard and saved as CSVs for downstream use.
Assumptions:
- All datasets will be filtered to our target set of ISOs (countries).
- World Bank data is fetched in chunks to avoid API errors.
- WRP religion data is mapped through a multi-step process to ensure maximum coverage.
- CEPII distance data is used as-is with minimal processing.
- DEMIG VISA data is extrapolated to cover up to 2024, then annualized
  Passport Index ISO3 snapshot majorities fill supported country-pairs from
  the first available Passport snapshot year onward.
- The final output CSVs will be stored in the 'csvs' directory for use in the feature pipeline.
"""


import wbdata
import pandas as pd
import numpy as np
import datetime
import requests
import zipfile
import io
import time
from pathlib import Path
from .mappings import COUNTRY_MAPPING, IGNORE_ENTITIES, COW_CODE_MAPPING, PWT_FALLBACK_ISOS
from project_paths import DATA_DIR, GRAVITY_CSV_DIR, GRAVITY_RAW_DIR, GRAPH_DATA_DIR
import logging
from geopy.distance import geodesic

# Add this near the top of your script (after imports)
logging.getLogger("shelved_cache").setLevel(logging.ERROR)
# Suppress wbdata logging
logging.getLogger("wbdata").setLevel(logging.ERROR)

# --- EXPANDED INDICATOR LIST ---
INDICATORS = {
    # --- Economic Size & Growth ---
    "NY.GDP.MKTP.CD": "GDP",                     # GDP (current US$)
    "NY.GDP.PCAP.CD": "GDP_per_capita",          # GDP per capita (current US$)
    "NY.GNP.MKTP.CD": "GNI",                     # GNI (current US$)
    "NY.GDP.MKTP.KD.ZG": "GDP_Growth_Rate",      # GDP growth (annual %)
    
    # --- Cost of Living & Income ---
    "PA.NUS.PPPC.RF": "Price_Level_Ratio",       # Price level ratio of PPP conversion factor
    "NY.ADJ.NNTY.PC.CD": "Avg_Income_per_Capita", # Adj. Net National Income per capita
    "FP.CPI.TOTL.ZG": "Inflation",               # Inflation, consumer prices (annual %)
    "SL.UEM.TOTL.ZS": "Unemployment",            # Unemployment, total (% of total labor force)

    # --- Trade & Connectivity ---
    "NE.TRD.GNFS.ZS": "Trade_Perc_GDP",          # Trade (% of GDP)
    "BX.KLT.DINV.CD.WD": "FDI_Inflows",          # Foreign direct investment, net inflows
    "BX.TRF.PWKR.DT.GD.ZS": "Remittances_Perc_GDP", # Personal remittances, received (% of GDP)
    
    # --- Demographics ---
    "SP.POP.TOTL": "Population",                 # Population, total
    "SP.POP.GROW": "Population_Growth",          # Population growth (annual %)
    "SP.DYN.LE00.IN": "Life_Expectancy",         # Life expectancy at birth
    "SP.URB.TOTL.IN.ZS": "Urban_Pop_Perc",       # Urban population (% of total)
    "EN.POP.DNST": "Pop_Density",                # Population density (people per sq. km)
    
    # --- Labor & Education ---
    "SL.TLF.TOTL.IN": "Labor_Force_Total",       # Labor force, total
    "SE.SEC.ENRR": "School_Enrollment_Sec",      # School enrollment, secondary (% gross)
    "SL.TLF.TOTL.FE.ZS": "Fem_Labor_Part",
}

# Directory setup
BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = GRAVITY_CSV_DIR
RAW_DIR = GRAVITY_RAW_DIR
CSV_DIR.mkdir(exist_ok=True)
RAW_DIR.mkdir(exist_ok=True)

PASSPORT_INDEX_DIR = RAW_DIR / "Passport_Index_Dataset"

STANDARD_GRAVITY_COLUMNS = ["iso3", "year"] + list(INDICATORS.values())

HEALTH_INDICATORS = {
    "SH.DYN.MORT": "Under5_Mortality_Rate",
    "SH.XPD.CHEX.GD.ZS": "Health_Expenditure_GDP",
    "SH.MED.BEDS.ZS": "Hospital_Beds_Per_1000",
    "SH.TBS.INCD": "Tuberculosis_Incidence",
    "SP.DYN.LE00.IN": "Life_Expectancy_WDI",
}

HEALTH_AUX_COLUMNS = ["target_outflow", "log_target_outflow"]

# -----------------------------------------------------------------------------
#              HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def download_and_extract(url, extract_to=RAW_DIR):
    """Downloads a ZIP file from a URL and extracts it to a raw folder."""
    print(f"[Gravity] Downloading data from {url}...")
    try:
        r = requests.get(url, stream=True)
        if r.status_code == 200:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            z.extractall(extract_to)
            print(f"[Gravity] Extracted contents to {extract_to}")
            return True
        else:
            print(f"[Error] Failed to download {url}. Status: {r.status_code}")
            return False
    except Exception as e:
        print(f"[Error] Exception during download: {e}")
        return False

def get_iso_mapping():
    """
    Returns a dictionary mapping: Name -> ISO3.
    Used to bridge external datasets (WRP/Names) to our Internal Standard (ISO3).
    """
    try:
        countries = wbdata.get_countries()
        # Create map: "United States" -> "USA"
        name_to_iso = {c['name'].strip(): c['id'] for c in countries}
        return name_to_iso
    except:
        print("[Error] Could not fetch WB metadata for mapping.")
        return {}

def resolve_graph_data_dir(graph_data_dir=None):
    """Return the graph data folder used for target ISO labels."""
    if graph_data_dir is not None:
        return Path(graph_data_dir)
    return GRAPH_DATA_DIR

def load_target_isos(graph_data_dir=None):
    """Load target ISO3 labels from the active graph dataset."""
    graph_dir = resolve_graph_data_dir(graph_data_dir)
    nodes_path = graph_dir / "node_labels.npy"
    if not nodes_path.exists():
        print(f"[Error] {nodes_path} not found. Cannot determine target countries.")
        return []

    master_nodes = np.load(nodes_path, allow_pickle=True)
    target_isos = set()
    for n in master_nodes:
        if isinstance(n, bytes):
            target_isos.add(n.decode("utf-8"))
        else:
            target_isos.add(str(n))
    return sorted(target_isos)

def audit_missing_gravity_isos(csv_path=None, labels_path=None, output_path=None):
    """
    Compare graph node ISO3 labels against gravity CSV coverage.
    Replaces the old find_missing_mappings.py logic.
    """
    csv_path = Path(csv_path) if csv_path is not None else CSV_DIR / "gravity_dataset_C_annual.csv"
    labels_path = Path(labels_path) if labels_path is not None else resolve_graph_data_dir() / "node_labels.npy"
    output_path = Path(output_path) if output_path is not None else BASE_DIR / "Analysis" / "reports" / "missing_iso_report.csv"

    print("[Gravity] Auditing dataset for missing ISOs...")
    if not csv_path.exists():
        print(f"[Error] {csv_path} not found.")
        return []
    if not labels_path.exists():
        print(f"[Error] {labels_path} not found.")
        return []

    df_existing = pd.read_csv(csv_path)
    existing_isos = set(df_existing["iso3"].dropna().astype(str).unique())
    node_labels = np.load(labels_path, allow_pickle=True)
    target_isos = {
        str(n) if not isinstance(n, (bytes, np.bytes_)) else n.decode("utf-8")
        for n in node_labels
    }

    missing_isos = sorted(target_isos - existing_isos)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"iso3": missing_isos}).to_csv(output_path, index=False)

    if missing_isos:
        print(f"[Gravity] Found {len(missing_isos)} missing ISOs. Report saved to {output_path}")
    else:
        print("[Gravity] No missing countries. All graph nodes have gravity data.")
    return missing_isos

def _ensure_gravity_columns(df):
    for col in STANDARD_GRAVITY_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[STANDARD_GRAVITY_COLUMNS]

def fetch_wb_forced_iso_patch(target_isos, start_year=1990, end_year=2024):
    """
    Fetch WDI rows one ISO at a time and force the requested ISO3 code.
    This folds fix_missing_data.py into the downloader.
    """
    if not target_isos:
        return pd.DataFrame(columns=STANDARD_GRAVITY_COLUMNS)

    print(f"[Gravity] Fetching forced WDI patch for {len(target_isos)} ISO codes...")
    data_date = (datetime.datetime(start_year, 1, 1), datetime.datetime(end_year, 12, 31))
    recovered = []
    failed = []

    for iso in sorted(set(target_isos)):
        try:
            print(f"  > Fetching patch for {iso}...")
            df_iso = wbdata.get_dataframe(INDICATORS, country=[iso], date=data_date, parse_dates=True)
            if df_iso.empty:
                failed.append(iso)
                continue

            df_iso.reset_index(inplace=True)
            df_iso["iso3"] = iso
            if "date" in df_iso.columns:
                try:
                    df_iso["year"] = df_iso["date"].dt.year
                except AttributeError:
                    df_iso["year"] = pd.to_datetime(df_iso["date"]).dt.year
            else:
                df_iso["year"] = pd.to_datetime(df_iso.index).year

            df_iso = _ensure_gravity_columns(df_iso)
            if df_iso[["GDP", "Population"]].notna().sum().sum() > 0:
                recovered.append(df_iso)
            else:
                failed.append(iso)
        except Exception as e:
            print(f"  [!] {iso}: WDI patch failed ({e})")
            failed.append(iso)

    if failed:
        print(f"[Gravity] WDI patch could not recover {len(failed)} ISOs: {', '.join(failed)}")
    if not recovered:
        return pd.DataFrame(columns=STANDARD_GRAVITY_COLUMNS)
    return pd.concat(recovered, ignore_index=True)

def apply_wb_repair_from_report(csv_path=None, report_path=None, start_year=1990, end_year=2024):
    """Append forced-ISO WDI patch rows from missing_iso_report.csv."""
    csv_path = Path(csv_path) if csv_path is not None else CSV_DIR / "gravity_dataset_C_annual.csv"
    report_path = Path(report_path) if report_path is not None else BASE_DIR / "Analysis" / "reports" / "missing_iso_report.csv"

    if not report_path.exists():
        print(f"[Gravity] Missing report not found at {report_path}; skipping WDI repair.")
        return None

    missing_df = pd.read_csv(report_path)
    target_isos = missing_df["iso3"].dropna().astype(str).unique().tolist()
    patch = fetch_wb_forced_iso_patch(target_isos, start_year=start_year, end_year=end_year)
    if patch.empty:
        print("[Gravity] No WDI repair rows recovered.")
        return None

    df_main = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(columns=STANDARD_GRAVITY_COLUMNS)
    df_final = pd.concat([df_main, patch], ignore_index=True)
    df_final.drop_duplicates(subset=["iso3", "year"], keep="last", inplace=True)
    df_final.sort_values(["iso3", "year"], inplace=True)
    df_final.to_csv(csv_path, index=False)
    print(f"[Gravity] WDI repair saved {csv_path} ({len(df_final)} rows).")
    return df_final

def apply_pwt_patch(csv_path=None, report_path=None, pwt_file=None):
    """
    Apply local Penn World Table rows for territories not covered well by WDI.
    Replaces fetch_pwt_patch.py.
    """
    csv_path = Path(csv_path) if csv_path is not None else CSV_DIR / "gravity_dataset_C_annual.csv"
    report_path = Path(report_path) if report_path is not None else BASE_DIR / "Analysis" / "reports" / "missing_iso_report.csv"
    pwt_file = Path(pwt_file) if pwt_file is not None else RAW_DIR / "pwt110.xlsx"

    print("[Gravity] Applying Penn World Table patch...")
    if not pwt_file.exists():
        print(f"[Gravity] PWT file not found at {pwt_file}; skipping.")
        return None
    if not csv_path.exists():
        print(f"[Gravity] Main CSV not found at {csv_path}; skipping PWT patch.")
        return None

    if report_path.exists():
        missing_df = pd.read_csv(report_path)
        target_isos = set(missing_df["iso3"].dropna().astype(str).unique())
    else:
        target_isos = set()
    target_isos.update(PWT_FALLBACK_ISOS)

    try:
        pwt = pd.read_excel(pwt_file, sheet_name="Data")
    except Exception as e:
        print(f"[Gravity] Failed to read PWT file: {e}")
        return None

    patch_data = pwt[pwt["countrycode"].isin(target_isos)].copy()
    found_isos = sorted(patch_data["countrycode"].dropna().astype(str).unique())
    if not found_isos:
        print("[Gravity] No matching PWT rows found.")
        return None

    df_patch = pd.DataFrame()
    df_patch["iso3"] = patch_data["countrycode"]
    df_patch["year"] = patch_data["year"]
    df_patch["GDP"] = patch_data["cgdpe"] * 1_000_000
    df_patch["Population"] = patch_data["pop"] * 1_000_000
    df_patch["GDP_per_capita"] = df_patch["GDP"] / df_patch["Population"]
    df_patch["Trade_Perc_GDP"] = (patch_data["csh_x"].abs() + patch_data["csh_m"].abs()) * 100
    df_patch = _ensure_gravity_columns(df_patch)

    df_main = pd.read_csv(csv_path)
    df_main = df_main[~df_main["iso3"].isin(found_isos)]
    df_final = pd.concat([df_main, df_patch], ignore_index=True)
    df_final.drop_duplicates(subset=["iso3", "year"], keep="last", inplace=True)
    df_final.sort_values(["iso3", "year"], inplace=True)
    df_final.to_csv(csv_path, index=False)

    print(f"[Gravity] PWT patch saved {csv_path}. Covered: {', '.join(found_isos)}")
    return df_final

def _migration_outflow_map(graph_data_dir):
    graph_dir = resolve_graph_data_dir(graph_data_dir)
    adj_path = graph_dir / "adj_matrices.npy"
    labels_path = graph_dir / "node_labels.npy"
    meta_path = graph_dir / "dataset_metadata.txt"
    if not (adj_path.exists() and labels_path.exists()):
        return {}

    start_year = 1995
    if meta_path.exists():
        for line in meta_path.read_text().splitlines():
            if line.startswith("START_YEAR"):
                try:
                    start_year = int(line.strip().split("=")[1])
                except (IndexError, ValueError):
                    start_year = 1995
                break

    adj = np.load(adj_path)
    nodes = np.load(labels_path, allow_pickle=True)
    nodes = [str(n) if not isinstance(n, bytes) else n.decode("utf-8") for n in nodes]
    outflows = adj.sum(axis=2)
    return {
        (iso, start_year + t_idx): outflows[t_idx, n_idx]
        for t_idx in range(len(adj))
        for n_idx, iso in enumerate(nodes)
    }

def augment_health_indicators(csv_path=None, output_path=None, graph_data_dir=None):
    """
    Add WDI health indicators and migration outflow utility columns.
    Replaces augment_health.py.
    """
    csv_path = Path(csv_path) if csv_path is not None else CSV_DIR / "gravity_dataset_C_annual.csv"
    output_path = Path(output_path) if output_path is not None else csv_path
    if not csv_path.exists():
        print(f"[Gravity] Source file not found: {csv_path}")
        return None

    print("[Gravity] Augmenting health indicators...")
    df_main = pd.read_csv(csv_path)
    target_isos = set(df_main["iso3"].dropna().astype(str).unique())
    min_year = int(df_main["year"].min())
    max_year = int(df_main["year"].max())

    try:
        df_new = wbdata.get_dataframe(HEALTH_INDICATORS)
        all_countries = wbdata.get_countries()
    except Exception as e:
        print(f"[Gravity] Health WDI fetch failed: {e}")
        return None

    df_new.reset_index(inplace=True)
    if "date" in df_new.columns:
        df_new.rename(columns={"date": "year"}, inplace=True)
    df_new["year"] = pd.to_numeric(df_new["year"], errors="coerce")
    df_new.dropna(subset=["year"], inplace=True)
    df_new["year"] = df_new["year"].astype(int)
    df_new = df_new[(df_new["year"] >= min_year) & (df_new["year"] <= max_year)]

    name_to_iso = {c["name"]: c["id"] for c in all_countries}
    country_col = "country"
    if country_col not in df_new.columns:
        candidates = df_new.select_dtypes(include=["object"]).columns
        country_col = next((c for c in candidates if c != "year" and c not in HEALTH_INDICATORS.values()), "country")

    df_new["iso3"] = df_new[country_col].map(name_to_iso)
    df_new.dropna(subset=["iso3"], inplace=True)
    df_new = df_new[df_new["iso3"].isin(target_isos)]

    drop_existing = list(HEALTH_INDICATORS.values()) + HEALTH_AUX_COLUMNS
    df_base = df_main.drop(columns=[c for c in drop_existing if c in df_main.columns])
    df_merged = pd.merge(
        df_base,
        df_new[["iso3", "year"] + list(HEALTH_INDICATORS.values())],
        on=["iso3", "year"],
        how="left",
    )

    outflow_map = _migration_outflow_map(graph_data_dir)
    if outflow_map:
        df_merged["target_outflow"] = df_merged.apply(
            lambda x: outflow_map.get((x["iso3"], int(x["year"])), np.nan),
            axis=1,
        )
        df_merged["log_target_outflow"] = np.log1p(df_merged["target_outflow"])

    df_merged.to_csv(output_path, index=False)
    print(f"[Gravity] Health augmentation saved {output_path}")
    return df_merged

# -----------------------------------------------------------------------------
#              WORLD BANK (DYNAMIC ECONOMIC)
# -----------------------------------------------------------------------------
def fetch_wb_raw_iso(target_isos, start_year, end_year):
    """
    Fetches raw annual WB data directly using ISO3 codes.
    Uses chunking and validation to avoid API Error 120.
    """
    print(f"[Gravity] Validating ISO codes and fetching WB data ({start_year}-{end_year})...")
    
    # 1. Validation: Get list of ALL valid World Bank ISOs first
    try:
        all_countries = wbdata.get_countries()
        valid_wb_isos = {c['id'] for c in all_countries}
    except Exception as e:
        print(f"[Warning] Could not fetch WB country list for validation: {e}")
        # Fallback: try all targets if validation fails
        valid_wb_isos = set(target_isos)

    # Filter our targets: Only ask for ISOs that WB actually knows
    valid_targets = sorted(list(set(target_isos).intersection(valid_wb_isos)))
    ignored = set(target_isos) - set(valid_targets)
    if ignored:
        print(f"[Gravity] Skipping {len(ignored)} ISOs not found in World Bank (e.g., {list(ignored)[:3]}...)")

    if not valid_targets:
        print("[Error] No valid World Bank ISOs found in target list.")
        return pd.DataFrame()

    # 2. Chunking: Split into batches of 50 to avoid URL length errors
    chunk_size = 50
    data_date = (datetime.datetime(start_year, 1, 1), datetime.datetime(end_year, 12, 31))
    dfs = []
    
    # We need the Name->ISO map to restore ISO codes later because WB returns Names
    iso_map = get_iso_mapping()

    for i in range(0, len(valid_targets), chunk_size):
        chunk = valid_targets[i:i+chunk_size]
        print(f"  > Fetching batch {i//chunk_size + 1}/{(len(valid_targets)//chunk_size)+1} ({len(chunk)} countries)...")
        
        try:
            # Fetch batch
            df_chunk = wbdata.get_dataframe(INDICATORS, country=chunk, date=data_date, parse_dates=True)
            
            if not df_chunk.empty:
                # Cleanup Chunk
                df_chunk.reset_index(inplace=True)
                df_chunk['country'] = df_chunk['country'].astype(str).str.strip()
                
                # Map Names back to ISO3
                # Note: valid_targets are ISOs, but the API returns Names (e.g. 'United States')
                # We use our map to get 'USA' back.
                df_chunk['iso3'] = df_chunk['country'].map(iso_map)
                
                # Drop rows where mapping failed (if any)
                df_chunk = df_chunk.dropna(subset=['iso3'])
                dfs.append(df_chunk)
                
        except Exception as e:
            print(f"  [!] Batch failed: {e}")
            continue

    if not dfs:
        print("[Error] All World Bank batches failed.")
        return pd.DataFrame()

    # 3. Combine
    df_wb = pd.concat(dfs, ignore_index=True)
    
    # Handle Date
    try:
        df_wb['year'] = df_wb['date'].dt.year
    except AttributeError:
        df_wb['year'] = pd.to_datetime(df_wb['date']).dt.year

    # Final Filter & Sort
    cols = ['iso3', 'year'] + list(INDICATORS.values())
    
    # Fill missing columns if any
    for c in cols:
        if c not in df_wb.columns:
            df_wb[c] = np.nan
            
    df_wb = df_wb[cols].sort_values(by=['iso3', 'year'])
    
    print(f"[Gravity] Successfully fetched {len(df_wb)} rows.")
    return df_wb

# -----------------------------------------------------------------------------
#              RELIGION (WRP - DYNAMIC CULTURAL)
# -----------------------------------------------------------------------------
def process_cow_religion(target_isos):
    """
    Fetches and processes World Religion Data.
    Fixes the mapping chain: WRP Code -> COW Map -> Name -> ISO3.
    """
    print("[Gravity] Processing Cultural Identity (WRP)...")
    
    local_file = RAW_DIR / "WRP_national.csv"
    if not local_file.exists():
        print("[Error] WRP_national.csv not found.")
        return
    
    df = pd.read_csv(local_file)
    
    # Pre-computation
    target_set = set(target_isos)
    name_to_iso = get_iso_mapping() # "United States" -> "USA"
    
    # Debug counters
    c_direct = 0
    c_cow = 0
    c_fail = 0

    def resolve_iso(row):
        nonlocal c_direct, c_cow, c_fail
        
        # WRP 'name' column contains 3-letter codes (e.g., 'USA', 'GFR', 'UKG')
        raw_code = str(row['name']).strip()
        
        # 1. DIRECT HIT: Is the WRP code already a valid target ISO?
        if raw_code in target_set:
            c_direct += 1
            return raw_code
            
        # 2. COW MAPPING HIT: WRP Code -> Country Name -> ISO
        # Check COW_CODE_MAPPING first (e.g. 'GFR' -> 'Germany')
        if raw_code in COW_CODE_MAPPING:
            std_name = COW_CODE_MAPPING[raw_code]
            
            # Normalize Name via COUNTRY_MAPPING if needed (e.g. 'Germany' -> 'Germany')
            # This handles cases where COW name differs from WB name
            wb_name = COUNTRY_MAPPING.get(std_name, std_name)
            
            # Map Name -> ISO
            if wb_name in name_to_iso:
                iso = name_to_iso[wb_name]
                if iso in target_set:
                    c_cow += 1
                    return iso
        
        # If we reach here, we couldn't resolve it
        c_fail += 1
        return None

    print("  > Mapping WRP codes to ISO3...")
    df['iso3'] = df.apply(resolve_iso, axis=1)
    
    # Report mapping health
    total_rows = len(df)
    mapped_rows = df['iso3'].notna().sum()
    print(f"  > Rows mapped: {mapped_rows}/{total_rows} "
          f"(Direct: {c_direct}, COW-Map: {c_cow}, Failed: {c_fail})")
    
    # 2. Drop unmapped rows
    df = df.dropna(subset=['iso3'])
    
    if df.empty:
        print("[Error] No religion rows mapped. Check mappings.py.")
        return

    # 3. Select Counts
    rel_map = {
        'chrstgen': 'pct_christian',
        'judgen': 'pct_judaism',
        'islmgen': 'pct_muslim',
        'hindgen': 'pct_hindu',
        'budgen': 'pct_buddhist',
        'nonrelig': 'pct_non_religious'
    }
    
    # Check available columns
    cols_to_use = [c for c in rel_map.keys() if c in df.columns]
    
    # 4. Aggregate by ISO + Year 
    # This automatically sums West (GFR) + East (GDR) -> Germany (DEU)
    df = df.groupby(['iso3', 'year'], as_index=False)[cols_to_use].sum()
    
    # 5. Normalize to Percentages
    rename_dict = {k: v for k, v in rel_map.items() if k in cols_to_use}
    df.rename(columns=rename_dict, inplace=True)
    
    final_cols = list(rename_dict.values())
    
    df['total_rel'] = df[final_cols].sum(axis=1)
    df = df[df['total_rel'] > 0] # Avoid div/0
    
    for c in final_cols:
        df[c] = df[c] / df['total_rel']
    
    df.drop(columns=['total_rel'], inplace=True)

    # 6. Filter for our Targets
    df = df[df['iso3'].isin(target_isos)]

    # 7. Extrapolate (1990 -> 2024)
    print(f"  > Extrapolating to 2024...")
    
    final_rows = []
    required_years = range(1990, 2025)
    
    for iso in df['iso3'].unique():
        group = df[df['iso3'] == iso].sort_values('year')
        group = group.drop_duplicates(subset=['year'], keep='last')
        group = group.set_index('year').reindex(required_years)
        
        group['iso3'] = iso
        # Preserve only values known by the first observation.  Backward
        # filling here would copy a later religion observation into earlier
        # forecasting years and contaminate causal feature generation.
        group = group.ffill()
        
        group = group.reset_index()
        final_rows.append(group)
        
    final_df = pd.concat(final_rows, ignore_index=True)
    
    out_path = CSV_DIR / "gravity_culture_religion.csv"
    final_df.to_csv(out_path, index=False)
    print(f"[Gravity] Saved {out_path} ({len(final_df['iso3'].unique())} ISOs covered)")
# -----------------------------------------------------------------------------
#              CEPII (STATIC RESISTANCE)
# -----------------------------------------------------------------------------
def process_cepii_distance(target_isos):
    """
    Fetches CEPII Gravity data.
    Uses 'iso_o' and 'iso_d' directly.
    """
    print("[Gravity] Processing Cultural Resistance (CEPII)...")
    url = "http://www.cepii.fr/DATA_DOWNLOAD/gravity/gravity_geo_dist.zip"
    
    # 1. Download
    local_file = RAW_DIR / "dist_cepii.xls"
    if not local_file.exists():
        if download_and_extract(url):
            found = list(RAW_DIR.glob("**/dist_cepii.xls"))
            if found:
                df = pd.read_excel(found[0])
            else:
                return
        else:
            return
    else:
        df = pd.read_excel(local_file)
        
    # 2. Filter by ISO3 (No name mapping needed!)
    # CEPII uses 'iso_o' (origin) and 'iso_d' (destination)
    valid_set = set(target_isos)
    df = df[df['iso_o'].isin(valid_set) & df['iso_d'].isin(valid_set)].copy()
    
    # 3. Rename columns
    df = df.rename(columns={'iso_o': 'source_iso', 'iso_d': 'target_iso'})
    
    # 4. Select features
    keep_cols = ['source_iso', 'target_iso', 'comlang_off', 'comlang_ethno', 'colony', 'dist']
    df = df[keep_cols]
    
    out_path = CSV_DIR / "gravity_resistance_static.csv"
    df.to_csv(out_path, index=False)
    print(f"[Gravity] Saved {out_path}")

# -----------------------------------------------------------------------------
#              DEMIG VISA (DYNAMIC POLICY)
# -----------------------------------------------------------------------------
def passport_requirement_to_demig_visa(requirement):
    """
    Map Passport Index travel status to DEMIG-compatible binary visa status.

    DEMIG output uses 1 for a pre-travel visa/restriction and 0 otherwise.
    Passport Index gives mixed encodings across releases:
    early 2019 codes, later abbreviations, then plain-text requirements.
    """
    if pd.isna(requirement):
        return np.nan

    value = str(requirement).strip().lower()
    if value in {"", "nan"}:
        return np.nan

    open_values = {
        "-1",       # same passport/destination
        "1",        # early Passport code: visa on arrival
        "3",        # early Passport code: visa free / duration-based access
        "vf",
        "visa free",
        "voa",
        "visa on arrival",
    }
    restricted_values = {
        "0",        # early Passport code: visa required
        "2",        # early Passport code: electronic authorization / e-visa
        "vr",
        "visa required",
        "eta",
        "e-visa",
        "evisa",
        "evw",
        "electronic visa",
        "hayya entry permit",
        "no admission",
        "covid ban",
    }

    if value in open_values:
        return 0
    if value in restricted_values:
        return 1

    try:
        float(value)
    except ValueError:
        is_numeric = False
    else:
        is_numeric = True
    if is_numeric:
        return 0

    if "visa free" in value or "arrival" in value:
        return 0
    if (
        "no admission" in value
        or "covid" in value
        or "visa required" in value
        or "e-visa" in value
        or "eta" in value
        or "evw" in value
        or "entry permit" in value
    ):
        return 1

    raise ValueError(f"Unknown Passport Index requirement: {requirement!r}")


def _passport_snapshot_files(passport_root=None):
    root = Path(passport_root) if passport_root is not None else PASSPORT_INDEX_DIR
    if not root.exists():
        return []

    snapshots = []
    candidate_names = [
        "passport-index-tidy-iso3.csv",
        "passport-index-matrix-iso3.csv",
        "passport-index-ISO-alpha-3.csv",
    ]
    for snapshot_dir in root.iterdir():
        if not snapshot_dir.is_dir():
            continue
        try:
            snapshot_date = datetime.date.fromisoformat(snapshot_dir.name)
        except ValueError:
            continue

        csv_path = None
        for candidate_name in candidate_names:
            candidate_path = snapshot_dir / candidate_name
            if candidate_path.exists():
                csv_path = candidate_path
                break
        if csv_path is not None:
            snapshots.append((snapshot_date, csv_path))
    return sorted(snapshots)


def _select_passport_snapshots_by_year(start_year, end_year, passport_root=None):
    snapshots = _passport_snapshot_files(passport_root)
    selected = {}

    for year in range(int(start_year), int(end_year) + 1):
        same_year = [(date, path) for date, path in snapshots if date.year == year]
        if same_year:
            selected[year] = same_year
        else:
            year_end = datetime.date(year, 12, 31)
            candidates = [(date, path) for date, path in snapshots if date <= year_end]
            if candidates:
                selected[year] = [max(candidates, key=lambda item: item[0])]

    return selected


def load_passport_index_annual_visa(
    target_isos=None,
    start_year=2017,
    end_year=2024,
    passport_root=None,
):
    """
    Load Passport Index ISO3 tidy snapshots and return annual DEMIG-style rows.

    Annual rows are the per-corridor majority status across all Passport Index
    snapshots in that calendar year. If a year has no same-year snapshot, the
    latest prior snapshot is carried forward. Ties resolve to visa required
    (``visa=1``), which is conservative for binary DEMIG compatibility.
    """
    selected = _select_passport_snapshots_by_year(start_year, end_year, passport_root)
    if not selected:
        return pd.DataFrame(columns=["source_iso", "target_iso", "year", "visa"]), {}

    valid_set = {str(iso).strip().upper() for iso in target_isos} if target_isos is not None else None
    frames = []
    snapshot_used = {}

    def load_snapshot(snapshot_date, csv_path):
        df = pd.read_csv(csv_path)
        df.columns = [str(c).strip() for c in df.columns]

        if "Passport" in df.columns and "Destination" in df.columns:
            requirement_col = "Requirement" if "Requirement" in df.columns else "Code" if "Code" in df.columns else df.columns[-1]
            out = df[["Passport", "Destination", requirement_col]].copy()
            out = out.rename(
                columns={
                    "Passport": "source_iso",
                    "Destination": "target_iso",
                    requirement_col: "passport_requirement",
                }
            )
        elif "Passport" in df.columns:
            out = df.melt(
                id_vars=["Passport"],
                var_name="target_iso",
                value_name="passport_requirement",
            )
            out = out.rename(columns={"Passport": "source_iso"})
        else:
            raise ValueError(f"Passport Index file has unsupported columns: {csv_path}")

        out["source_iso"] = out["source_iso"].astype(str).str.strip().str.upper()
        out["target_iso"] = out["target_iso"].astype(str).str.strip().str.upper()

        if valid_set is not None:
            out = out[out["source_iso"].isin(valid_set) & out["target_iso"].isin(valid_set)]

        out["visa"] = out["passport_requirement"].apply(passport_requirement_to_demig_visa)
        unknown = out[out["visa"].isna()]["passport_requirement"].dropna().unique()
        if len(unknown):
            raise ValueError(f"Unmapped Passport Index requirements in {csv_path}: {sorted(map(str, unknown))}")

        same_country = out["source_iso"] == out["target_iso"]
        out.loc[same_country, "visa"] = 0
        out = out[["source_iso", "target_iso", "visa"]]
        out["visa"] = out["visa"].astype(int)
        out = out.groupby(["source_iso", "target_iso"], as_index=False)["visa"].max()
        out["snapshot_date"] = snapshot_date.isoformat()
        return out

    for year, snapshots_for_year in sorted(selected.items()):
        snapshot_frames = []
        snapshot_used[year] = [snapshot_date.isoformat() for snapshot_date, _ in snapshots_for_year]

        for snapshot_date, csv_path in snapshots_for_year:
            snapshot_frames.append(load_snapshot(snapshot_date, csv_path))

        if not snapshot_frames:
            continue

        snapshot_df = pd.concat(snapshot_frames, ignore_index=True)
        annual = (
            snapshot_df
            .groupby(["source_iso", "target_iso"], as_index=False)
            .agg(visa_sum=("visa", "sum"), observations=("visa", "size"))
        )
        annual["visa"] = (annual["visa_sum"] * 2 >= annual["observations"]).astype(int)
        annual["year"] = int(year)
        annual = annual[["source_iso", "target_iso", "year", "visa"]]
        frames.append(annual)

    if not frames:
        return pd.DataFrame(columns=["source_iso", "target_iso", "year", "visa"]), snapshot_used
    return pd.concat(frames, ignore_index=True), snapshot_used


def fill_demig_visa_with_passport_index(
    policy_csv=None,
    target_isos=None,
    start_year=2017,
    end_year=None,
    passport_root=None,
    dry_run=False,
):
    """
    Overlay Passport Index ISO3 visa statuses onto gravity_policy_dynamic.csv.

    Existing DEMIG rows before start_year are kept unchanged. From start_year
    onward, Passport-covered ISO3 pairs replace DEMIG extrapolations; DEMIG-only
    pairs remain in place.
    """
    policy_path = Path(policy_csv) if policy_csv is not None else CSV_DIR / "gravity_policy_dynamic.csv"
    if not policy_path.exists():
        raise FileNotFoundError(f"{policy_path} not found. Run process_demig_visa first.")

    df_policy = pd.read_csv(policy_path)
    required = {"source_iso", "target_iso", "year", "visa"}
    missing = required - set(df_policy.columns)
    if missing:
        raise ValueError(f"{policy_path} missing columns: {sorted(missing)}")

    df_policy = df_policy[["source_iso", "target_iso", "year", "visa"]].copy()
    df_policy["source_iso"] = df_policy["source_iso"].astype(str).str.strip().str.upper()
    df_policy["target_iso"] = df_policy["target_iso"].astype(str).str.strip().str.upper()
    df_policy["year"] = df_policy["year"].astype(int)
    df_policy["visa"] = pd.to_numeric(df_policy["visa"], errors="coerce").fillna(0).astype(int)

    if end_year is None:
        end_year = int(df_policy["year"].max())

    if target_isos is None:
        target_isos = sorted(set(df_policy["source_iso"]) | set(df_policy["target_iso"]))

    df_passport, snapshot_used = load_passport_index_annual_visa(
        target_isos=target_isos,
        start_year=start_year,
        end_year=end_year,
        passport_root=passport_root,
    )
    if df_passport.empty:
        print("[Gravity] Passport Index fill found no rows. No changes made.")
        return {
            "written": False,
            "policy_csv": str(policy_path),
            "passport_rows": 0,
            "snapshots": snapshot_used,
        }

    df_passport = df_passport[df_passport["year"].isin(df_policy["year"].unique())].copy()
    policy_idx = df_policy.set_index(["source_iso", "target_iso", "year"])
    passport_idx = df_passport.set_index(["source_iso", "target_iso", "year"])

    overlap_idx = policy_idx.index.intersection(passport_idx.index)
    changed = int(
        (
            policy_idx.loc[overlap_idx, "visa"].astype(int).values
            != passport_idx.loc[overlap_idx, "visa"].astype(int).values
        ).sum()
    )
    new_rows = int(len(passport_idx.index.difference(policy_idx.index)))

    kept = policy_idx.loc[~policy_idx.index.isin(passport_idx.index)].reset_index()
    combined = pd.concat([kept, passport_idx.reset_index()], ignore_index=True)
    combined = combined.sort_values(["year", "source_iso", "target_iso"]).reset_index(drop=True)
    combined["visa"] = combined["visa"].astype(int)

    stats = {
        "written": not dry_run,
        "policy_csv": str(policy_path),
        "start_year": int(start_year),
        "end_year": int(end_year),
        "snapshots": snapshot_used,
        "passport_rows": int(len(df_passport)),
        "overlap_rows": int(len(overlap_idx)),
        "changed_rows": changed,
        "new_rows": new_rows,
        "old_total_rows": int(len(df_policy)),
        "new_total_rows": int(len(combined)),
    }

    print(
        "[Gravity] Passport Index fill "
        f"{start_year}-{end_year}: {len(df_passport)} rows, "
        f"{len(overlap_idx)} matched, {changed} changed, {new_rows} added."
    )
    print(f"[Gravity] Passport snapshots: {snapshot_used}")

    if dry_run:
        print(f"[Gravity] Dry run. Would write {policy_path}.")
        return stats

    combined.to_csv(policy_path, index=False)
    print(f"[Gravity] Updated {policy_path}")
    return stats


def process_demig_visa(target_isos):
    """
    Fetches DEMIG VISA data.
    Uses 'UN 3-digit code' (ISO3) from the raw file to match targets.
    Extrapolates 2014 -> 2024, then fills available years with Passport Index ISO3 data.
    """
    print("[Gravity] Processing Policy Barriers (DEMIG VISA)...")
    local_file = RAW_DIR / "DEMIG_VISA_data.xlsx"
    if not local_file.exists(): return

    # 1. Load & clean headers
    try:
        # Sniff header row
        df_sniff = pd.read_excel(local_file, sheet_name=0, header=None, nrows=20)
        header_idx = None
        for idx, row in df_sniff.iterrows():
            if row.astype(str).str.contains("Country of visa issuance", case=False).any():
                header_idx = idx
                break
        if header_idx is None: return
        df = pd.read_excel(local_file, sheet_name=0, header=header_idx)
    except: return

    # 2. Identify Columns
    # DEMIG has names AND codes. We prefer codes: 'UN 3-digit code' (for destination) and 'UN 3-digit code.1' (for origin)
    # Let's inspect column names based on snippet provided earlier
    # "Country of visa issuance" -> Destination
    # "Nationality of traveller" -> Origin
    # There should be "UN 3-digit code" next to them.
    
    df.columns = [str(c).strip() for c in df.columns]
    
    # Find ISO columns (assuming they contain '3-digit')
    iso_cols = [c for c in df.columns if '3-digit' in c]
    if len(iso_cols) < 2:
        print("[Error] Could not find ISO code columns in DEMIG.")
        return
        
    # Usually: First one is Destination (Issuer), Second is Origin (Traveller)
    col_dest_iso = iso_cols[0]
    col_orig_iso = iso_cols[1]
    
    df = df.rename(columns={col_dest_iso: 'target_iso', col_orig_iso: 'source_iso'})

    # 3. Identify Valid Years (1990-2014)
    # The snippet confirms data goes up to 2014.
    valid_years = [c for c in df.columns if c.isdigit() and 1990 <= int(c) <= 2014]
    
    # Coerce to numeric
    for y in valid_years:
        df[y] = pd.to_numeric(df[y], errors='coerce').fillna(0)

    # 4. Filter Targets
    valid_set = set(target_isos)
    df = df[df['source_iso'].isin(valid_set) & df['target_iso'].isin(valid_set)]

    # 5. Extrapolate (Pivot -> FFill -> Melt)
    print(f"[Gravity] Extrapolating Visa data from 2014 to 2024...")
    
    # Pivot
    df_pivot = df.pivot_table(
        index=['source_iso', 'target_iso'],
        values=valid_years,
        aggfunc='max'
    )
    
    # Reindex columns to 2024
    required_years = [str(y) for y in range(1990, 2025)]
    df_pivot = df_pivot.reindex(columns=required_years)
    
    # Forward Fill
    df_pivot = df_pivot.ffill(axis=1)
    df_pivot = df_pivot.fillna(0)
    
    # Melt
    df_out = df_pivot.reset_index().melt(
        id_vars=['source_iso', 'target_iso'],
        var_name='year',
        value_name='visa'
    )
    
    # Binarize
    df_out['visa'] = df_out['visa'].apply(lambda x: 1 if x > 0 else 0)
    
    out_path = CSV_DIR / "gravity_policy_dynamic.csv"
    df_out.to_csv(out_path, index=False)
    print(f"[Gravity] Saved {out_path}")
    fill_demig_visa_with_passport_index(policy_csv=out_path, target_isos=target_isos, start_year=2017)

# -----------------------------------------------------------------------------
#              GEOGRAPHY (LAT/LON/BORDERS)
# -----------------------------------------------------------------------------
def fetch_geo_metadata(target_isos):
    """
    Fetches Lat, Lon, and Border data for all target ISOs.
    """
    print(f"[Gravity] Fetching Geo Metadata for {len(target_isos)} ISOs...")
    
    # 1. Get WB Metadata for Lat/Lon
    # WB metadata is indexed by ISO code (id)
    try:
        wb_meta = wbdata.get_countries()
    except:
        wb_meta = []
        
    wb_lookup = {}
    for entry in wb_meta:
        iso = entry['id']
        try:
            lon = float(entry['longitude'])
            lat = float(entry['latitude'])
            wb_lookup[iso] = {'lat': lat, 'lon': lon}
        except:
            continue

    country_registry = {}
    
    for iso in target_isos:
        if iso in IGNORE_ENTITIES: continue
        
        if iso in wb_lookup:
            country_registry[iso] = {
                'lat': wb_lookup[iso]['lat'],
                'lon': wb_lookup[iso]['lon'],
                'neighbors_iso': [] 
            }
        else:
            print(f"[Warning] No WB coordinates found for: {iso}")
            # Init placeholder to allow loop to continue, maybe check manual map later
            country_registry[iso] = {'lat': 0.0, 'lon': 0.0, 'neighbors_iso': []}

    # 2. Fetch Borders via REST Countries API
    print("[Gravity] Fetching Border Adjacency (REST Countries API)...")
    
    iso_list = list(country_registry.keys())
    chunk_size = 20
    
    for i in range(0, len(iso_list), chunk_size):
        chunk = iso_list[i:i+chunk_size]
        if not chunk: continue
        
        code_str = ",".join(chunk)
        url = f"https://restcountries.com/v3.1/alpha?codes={code_str}&fields=cca3,borders"
        
        try:
            resp = requests.get(url)
            if resp.status_code == 200:
                data = resp.json()
                for item in data:
                    my_iso = item.get('cca3')
                    borders = item.get('borders', [])
                    if my_iso in country_registry:
                        country_registry[my_iso]['neighbors_iso'] = borders
        except Exception as e:
            print(f"[Error] REST API Request failed: {e}")
        
        time.sleep(0.5)

    return country_registry

def generate_geo_matrix(target_isos):
    """
    Computes N*N edge list with Distance (km) and Contiguity (0/1).
    """
    registry = fetch_geo_metadata(target_isos)
    valid_targets = sorted(list(registry.keys()))
    
    edge_rows = []
    print(f"[Gravity] Calculating Geodesic Distances for {len(valid_targets)}² pairs...")
    
    for src in valid_targets:
        src_meta = registry[src]
        src_coords = (src_meta['lat'], src_meta['lon'])
        src_neighbors = set(src_meta['neighbors_iso'])
        
        for dst in valid_targets:
            if src == dst: continue
                
            dst_meta = registry[dst]
            dst_coords = (dst_meta['lat'], dst_meta['lon'])
            
            # Distance
            try:
                dist_km = geodesic(src_coords, dst_coords).kilometers
            except:
                dist_km = -1.0
                
            # Contiguity
            is_neighbor = 1 if dst in src_neighbors else 0
            
            edge_rows.append({
                'source_iso': src,
                'target_iso': dst,
                'distance_km': dist_km,
                'contiguity': is_neighbor
            })
            
    return pd.DataFrame(edge_rows)

# -----------------------------------------------------------------------------
#              MAIN CONTROLLER
# -----------------------------------------------------------------------------
def run_downloader(
    fetch_wb=False,
    fetch_geo=False,
    fetch_culture=True,
    fetch_policy=False,
    repair_missing=False,
    apply_pwt=False,
    augment_health=False,
    audit_missing=False,
    graph_data_dir=None,
):
    
    print(f"\n[Gravity] --- Starting Downloader (Unified Dataset C) ---")
    
    # 1. Load Master Node List (ISO3)
    active_graph_dir = resolve_graph_data_dir(graph_data_dir)
    target_list = load_target_isos(active_graph_dir)
    if not target_list:
        return

    print(f"[Gravity] Targets: {len(target_list)} ISO3 codes loaded from {active_graph_dir}.")

    # 2. Run Modules
    
    # World Bank (Dynamic Economic)
    if fetch_wb:
        print(f"\n[Gravity] --- Processing World Bank (Economic) ---")
        df_wb = fetch_wb_raw_iso(target_list, 1990, 2024)
        if not df_wb.empty:
            out_path = CSV_DIR / "gravity_dataset_C_annual.csv"
            df_wb.to_csv(out_path, index=False)
            print(f"[Gravity] Saved {out_path}")

    # Geography (Static)
    if fetch_geo:
        print(f"\n[Gravity] --- Processing Geography ---")
        df_geo = generate_geo_matrix(target_list)
        df_geo.to_csv(CSV_DIR / "gravity_geo_matrix.csv", index=False)

    # Culture (Static/Dynamic)
    if fetch_culture:
        print(f"\n[Gravity] --- Processing Culture ---")
        process_cow_religion(target_list)
        process_cepii_distance(target_list)

    # Policy (Dynamic)
    if fetch_policy:
        print(f"\n[Gravity] --- Processing Policy ---")
        process_demig_visa(target_list)

    if repair_missing:
        print(f"\n[Gravity] --- Applying Missing-ISO WDI Repair ---")
        apply_wb_repair_from_report()

    if apply_pwt:
        print(f"\n[Gravity] --- Applying PWT Fallback Patch ---")
        apply_pwt_patch()

    if augment_health:
        print(f"\n[Gravity] --- Applying Health Augmentation ---")
        augment_health_indicators(graph_data_dir=active_graph_dir)

    if audit_missing:
        print(f"\n[Gravity] --- Auditing Final Coverage ---")
        audit_missing_gravity_isos(labels_path=active_graph_dir / "node_labels.npy")

if __name__ == "__main__":
    # Rebuild the patched gravity dataset used by the current thesis pipeline.
    run_downloader(
        fetch_wb=True,
        fetch_geo=False,
        fetch_culture=False,
        fetch_policy=False,
        repair_missing=False,
        apply_pwt=True,
        augment_health=True,
        audit_missing=True,
    )
