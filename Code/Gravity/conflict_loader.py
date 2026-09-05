"""
conflict_loader.py
------------------
Handles the ingestion of UCDP Organized Violence Data (Country-Year).
Maps GWNO codes to ISO3 and AGGREGATES duplicates (e.g., West/East Germany).
"""
import pandas as pd
import numpy as np
from pathlib import Path
from project_paths import GRAVITY_RAW_DIR

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ORGANIZED_VIOLENCE_PATH = GRAVITY_RAW_DIR / "UCDP" / "organizedviolencecy_v25_1.csv"

# Static Map: GWNO ID -> ISO3
GWNO_TO_ISO3 = {
    # --- Americas ---
    2: 'USA', 20: 'CAN', 31: 'BHS', 40: 'CUB', 41: 'HTI', 42: 'DOM', 51: 'JAM', 52: 'TTO', 53: 'BRB',
    54: 'DMA', 55: 'GRD', 56: 'LCA', 57: 'VCT', 58: 'ATG', 60: 'KNA',
    70: 'MEX', 80: 'BLZ', 90: 'GTM', 91: 'HND', 92: 'SLV', 93: 'NIC', 94: 'CRI', 95: 'PAN',
    100: 'COL', 101: 'VEN', 110: 'GUY', 115: 'SUR', 130: 'ECU', 135: 'PER', 140: 'BRA',
    145: 'BOL', 150: 'PRY', 155: 'CHL', 160: 'ARG', 165: 'URY', 
    
    # --- Europe ---
    200: 'GBR', 205: 'IRL', 210: 'NLD', 211: 'BEL', 212: 'LUX', 220: 'FRA', 221: 'MCO', 223: 'LIE',
    225: 'CHE', 230: 'ESP', 232: 'AND', 235: 'PRT', 255: 'DEU', 260: 'DEU', 265: 'DDR',
    290: 'POL', 305: 'AUT', 310: 'HUN', 315: 'CSK', 316: 'CZE', 317: 'SVK', 
    325: 'ITA', 327: 'VAT', 331: 'SMR', 338: 'MLT', 339: 'ALB', 341: 'MNE', 343: 'MKD', 344: 'HRV', 
    345: 'YUG', 346: 'BIH', 347: 'XKX', 349: 'SVN', 
    350: 'GRC', 352: 'CYP', 355: 'BGR', 359: 'MDA', 360: 'ROU', 365: 'RUS', 366: 'EST',
    367: 'LVA', 368: 'LTU', 369: 'UKR', 370: 'BLR', 371: 'ARM', 372: 'GEO', 373: 'AZE',
    375: 'FIN', 380: 'SWE', 385: 'NOR', 390: 'DNK', 395: 'ISL', 
    
    # --- Africa ---
    402: 'CPV', 403: 'STP', 404: 'GNB', 411: 'GNQ', 420: 'GMB', 432: 'MLI', 433: 'SEN', 
    434: 'BEN', 435: 'MRT', 436: 'NER', 437: 'CIV', 438: 'GIN', 439: 'BFA', 450: 'LBR', 
    451: 'SLE', 452: 'GHA', 461: 'TGO', 471: 'CMR', 475: 'NGA', 481: 'GAB', 482: 'CAF', 
    483: 'TCD', 484: 'COG', 490: 'COD', 500: 'UGA', 501: 'KEN', 510: 'TZA', 516: 'BDI', 
    517: 'RWA', 520: 'SOM', 522: 'DJI', 530: 'ETH', 531: 'ERI', 540: 'AGO', 541: 'MOZ', 
    551: 'ZMB', 552: 'ZWE', 553: 'MWI', 560: 'ZAF', 565: 'NAM', 570: 'LSO', 571: 'BWA', 
    572: 'SWZ', 580: 'MDG', 581: 'COM', 590: 'MUS', 591: 'SYC',
    600: 'MAR', 615: 'DZA', 616: 'TUN', 620: 'LBY', 625: 'SDN', 626: 'SSD', 
    
    # --- Middle East ---
    630: 'IRN', 640: 'TUR', 645: 'IRQ', 651: 'EGY', 652: 'SYR', 660: 'LBN', 663: 'JOR', 666: 'ISR',
    670: 'SAU', 678: 'YEM', 680: 'YEM', 690: 'KWT', 692: 'BHR', 694: 'QAT', 696: 'ARE', 698: 'OMN', 
    
    # --- Asia ---
    700: 'AFG', 701: 'TKM', 702: 'TJK', 703: 'KGZ', 704: 'UZB', 705: 'KAZ',
    710: 'CHN', 712: 'MNG', 713: 'TWN', 731: 'PRK', 732: 'KOR', 740: 'JPN', 750: 'IND',
    760: 'BTN', 770: 'PAK', 771: 'BGD', 775: 'MMR', 780: 'LKA', 781: 'MDV', 790: 'NPL',
    800: 'THA', 811: 'KHM', 812: 'LAO', 816: 'VNM', 820: 'MYS', 830: 'SGP', 835: 'BRN',
    840: 'PHL', 850: 'IDN', 860: 'TLS', 
    
    # --- Oceania ---
    900: 'AUS', 910: 'PNG', 920: 'NZL', 935: 'VUT', 940: 'SLB', 950: 'FJI',
    970: 'KIR', 971: 'NRU', 972: 'TON', 973: 'TUV', 983: 'MHL', 986: 'PLW', 987: 'FSM', 990: 'WSM'
}

REQUIRED_ORGANIZED_VIOLENCE_COLUMNS = [
    "country_id_cy",
    "year_cy",
    "sb_total_deaths_best_cy",
    "ns_total_deaths_best_cy",
    "os_total_deaths_best_cy",
]

def load_organized_violence(filepath: Path = None):
    """
    Loads, Maps, and AGGREGATES UCDP data.
    Ensures unique (iso3, year) keys.
    """
    filepath = Path(filepath) if filepath is not None else DEFAULT_ORGANIZED_VIOLENCE_PATH
    if not filepath.exists():
        print(f"[Conflict] File not found: {filepath}")
        return None
        
    df = pd.read_csv(filepath)
    missing_cols = [c for c in REQUIRED_ORGANIZED_VIOLENCE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"[Conflict] Missing required columns: {missing_cols}")
    
    # 1. Map GWNO to ISO3
    df['iso3'] = df['country_id_cy'].map(GWNO_TO_ISO3)
    
    # 2. Filter Valid Rows
    df = df.dropna(subset=['iso3'])
    
    # 3. Calculate Raw Deaths per Row
    cols = ['sb_total_deaths_best_cy', 'ns_total_deaths_best_cy', 'os_total_deaths_best_cy']
    df[cols] = df[cols].fillna(0)
    
    # --- MODIFICATION START ---
    # We now rename these to cleaner internal names immediately to keep them through aggregation
    rename_map = {
        'sb_total_deaths_best_cy': 'sb_deaths',
        'ns_total_deaths_best_cy': 'ns_deaths',
        'os_total_deaths_best_cy': 'os_deaths'
    }
    df.rename(columns=rename_map, inplace=True)
    
    # Re-calculate total deaths to be sure (row-wise)
    # Note: UCDP usually provides a total column, but summing components is safer for consistency
    df['total_deaths'] = df[['sb_deaths', 'ns_deaths', 'os_deaths']].sum(axis=1)
    
    # 4. AGGREGATE by ISO3 + Year
    # This fixes the "Germany Problem" (merging West+East Germany into one DEU entry)
    # We now sum the granular columns as well
    agg_cols = ['total_deaths', 'sb_deaths', 'ns_deaths', 'os_deaths']
    
    grouped = df.groupby(['iso3', 'year_cy'])[agg_cols].sum().reset_index()
    grouped.rename(columns={'year_cy': 'year'}, inplace=True)
    
    # 5. Create Features from Aggregated Data
    # Main Log Feature
    grouped['conflict_deaths_log'] = np.log1p(grouped['total_deaths'])
    
    # Granular Log Features (New Keys)
    grouped['sb_deaths_log'] = np.log1p(grouped['sb_deaths'])
    grouped['ns_deaths_log'] = np.log1p(grouped['ns_deaths'])
    grouped['os_deaths_log'] = np.log1p(grouped['os_deaths'])
    
    # Binary Flags
    grouped['is_conflict'] = (grouped['total_deaths'] >= 25).astype(int)
    grouped['is_war'] = (grouped['total_deaths'] >= 1000).astype(int)
    
    return grouped
