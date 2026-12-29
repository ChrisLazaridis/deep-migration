"""Rebuilds the committed covariate tables from the raw files.

Run it with `python -m deep_migration.data.gravity.build`. `sources` tells where the raw files go.
The list of countries (`tables/countries.parquet`, ISO 3166 plus Kosovo) is not rebuilt.
"""

import logging

import polars as pl

from deep_migration.data.gravity import climate, conflict, economy, pairs, religion, stocks, store, visa

logger = logging.getLogger(__name__)


def build_country_years():
    """Build the table of all country covariates, one row per value.

    Returns:
        A table with `country`, `year`, `feature`, `value` and `source`, sorted by feature, country and year.
    """
    table = pl.concat([economy.build(), religion.build(), conflict.build(), climate.build()])
    return table.sort("feature", "country", "year")


BUILDERS = {
    "country_year": build_country_years,
    "pairs": pairs.build,
    "visa_needed": visa.build,
    "migrant_stock": stocks.build,
}


def main():
    """Build every table and save it as parquet."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name, build in BUILDERS.items():
        table = build()
        table.write_parquet(store.TABLES / f"{name}.parquet")
        logger.info("%s: %d rows", name, len(table))


if __name__ == "__main__":
    main()
