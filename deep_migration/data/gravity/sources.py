"""Where the raw files behind the covariate tables come from.

They are only needed to rebuild the tables. `raw_file` downloads what a program may download. The
others have to be fetched in a browser and put into the folder by hand.
"""

import dataclasses
import logging
import pathlib
import shutil
import urllib.request

RAW_FOLDER = pathlib.Path("Data/gravity")

# The climate portal refuses the name that Python sends by default.
USER_AGENT = "research-data-client"

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Source:
    """One raw file, or one folder of files.

    Attributes:
        file: Its name in the raw folder. In a source with many files, `{}` stands for the part that differs.
        page: Web page of the data.
        url: Address for the download, or None if it has to be fetched by hand. It has `{}` where `file` has one.
    """

    file: str
    page: str
    url: str | None = None


SOURCES = {
    "world_bank": Source(
        file="WDI_CSV.zip",
        page="https://datatopics.worldbank.org/world-development-indicators/",
        url="https://databank.worldbank.org/data/download/WDI_CSV.zip",
    ),
    "world_bank_capitals": Source(
        file="all.json",
        page="https://datahelpdesk.worldbank.org/knowledgebase/articles/898590-country-api-queries",
        url="https://api.worldbank.org/v2/country/all?format=json&per_page=400",
    ),
    "un_population": Source(
        file="WPP2024_Demographic_Indicators_Medium.csv.gz",
        page="https://population.un.org/wpp/",
        url="https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20%28Standard%29/CSV_FILES/"
        "WPP2024_Demographic_Indicators_Medium.csv.gz",
    ),
    "penn_world_table": Source(
        file="pwt110.xlsx",
        page="https://www.rug.nl/ggdc/productivity/pwt/",
        url="https://dataverse.nl/api/access/datafile/554105",
    ),
    "cepii_gravity": Source(
        file="Gravity_csv_V202211.zip",
        page="https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8",
        url="https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip",
    ),
    "cepii_geodist": Source(
        file="dist_cepii.zip",
        page="https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=6",
        url="https://www.cepii.fr/distance/dist_cepii.zip",
    ),
    "world_religion_project": Source(
        file="WRP_national.csv",
        page="https://correlatesofwar.org/data-sets/world-religion-data/",
        url="https://correlatesofwar.org/wp-content/uploads/WRP_national.csv",
    ),
    "ucdp": Source(
        file="organizedviolencecy-261-csv.zip",
        page="https://ucdp.uu.se/downloads/",
        url="https://ucdp.uu.se/downloads/organizedviolencecy/organizedviolencecy-261-csv.zip",
    ),
    "ucdp_prio": Source(
        file="ucdp-prio-acd-261-csv.zip",
        page="https://ucdp.uu.se/downloads/",
        url="https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261-csv.zip",
    ),
    "prio_battle_deaths": Source(
        file="PRIO Battle Deaths Dataset 31.xls",
        page="https://www.prio.org/data/1",
        url="https://cdn.cloud.prio.org/files/d21ef702-a546-45a8-b3c9-5b520dcc1239/"
        "PRIO%20Battle%20Deaths%20Dataset%2031.xls?inline=true",
    ),
    "cru_cy": Source(
        file="cru_cy/{}",
        page="https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/crucy.2606161920.v4.10/",
        url="https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/crucy.2606161920.v4.10/countries/{}",
    ),
    "cckp": Source(
        file="cckp/{}.json",
        page="https://climateknowledgeportal.worldbank.org/",
        url="https://cckpapi.worldbank.org/cckp/v1/cru-x0.5_timeseries_{}_timeseries_annual_1901-2022_mean_"
        "historical_cru_ts4.07_mean/all_countries?_format=json",
    ),
    "demig_visa": Source(
        file="DEMIG_VISA_data.xlsx",
        page="https://www.migrationinstitute.net/demig",
    ),
    "passport_index": Source(
        file="passport_index",
        page="https://github.com/ilyankou/passport-index-dataset",
    ),
    "passport_index_latest": Source(
        file="passport-index-tidy-iso3.csv",
        page="https://github.com/imorte/passport-index-data",
        url="https://raw.githubusercontent.com/imorte/passport-index-data/master/passport-index-tidy-iso3.csv",
    ),
    "oecd_stock": Source(
        file="OECD_Stocks.csv",
        page="https://data-explorer.oecd.org/",
    ),
    "un_stock": Source(
        file="undesa_pd_2024_ims_stock_by_sex_destination_and_origin.xlsx",
        page="https://www.un.org/development/desa/pd/content/international-migrant-stock",
    ),
    # Export it with all countries, all years and the total of both sexes.
    "world_bank_stock": Source(
        file="P_Data_Extract_From_Global_Bilateral_Migration.zip",
        page="https://databank.worldbank.org/source/global-bilateral-migration",
    ),
}


def raw_file(name, part=""):
    """Return the path of a raw file and download it first if it is missing.

    Args:
        name: One of the names in `SOURCES`.
        part: For a source with many files, the text that replaces `{}` in its file and address.

    Returns:
        The path of the file in the raw folder.

    Raises:
        FileNotFoundError: If the file is missing and has to be fetched by hand.
    """
    source = SOURCES[name]
    path = RAW_FOLDER / source.file.format(part)
    if path.exists():
        return path
    if source.url is None:
        raise FileNotFoundError(f"Get '{source.file}' from {source.page} and put it into {RAW_FOLDER}.")
    url = source.url.format(part)
    logger.info("Downloading %s", url)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response, partial.open("wb") as target:
        shutil.copyfileobj(response, target)
    return partial.rename(path)
