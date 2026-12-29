"""Counts the people who live closer to an origin than a destination does.

Radiation models call them intervening opportunities: a migrant could have stopped with them on the way.
Distances are those between capitals. An unknown distance counts as the median distance. A country exactly as
far away as the destination is not closer.
"""

import numpy as np
import polars as pl

from deep_migration.data.gravity import store

EARTH_RADIUS_KM = 6371

# Name of the covariate, and whether people count less the further they are from the direction of the destination.
PEOPLE_CLOSER_FEATURES = {"people_closer": False, "people_closer_same_direction": True}


def people_closer(name, populations):
    """Count the people closer to every origin than each destination.

    Args:
        name: One of the names in `PEOPLE_CLOSER_FEATURES`.
        populations: Table with `country`, `year` and `population`, without gaps, for all countries.

    Returns:
        A table with `origin`, `destination`, `year` and the count, for all pairs of countries. The
        people of the origin and of the destination themselves are not in it.
    """
    distances = _distances()  # [countries, countries]
    weights = _weights(distances, PEOPLE_CLOSER_FEATURES[name])  # [origins, destinations, countries]
    wide = populations.pivot(on="year", index="country", values="population").sort("country")
    people = weights @ wide.drop("country").to_numpy()  # [origins, destinations, years]

    countries = wide["country"].to_frame()
    years = pl.DataFrame({"year": wide.columns[1:]}).cast(populations.schema["year"])
    pairs = countries.rename({"country": "origin"}).join(countries.rename({"country": "destination"}), how="cross")
    return pairs.join(years, how="cross").with_columns(pl.Series(name, people.ravel()))


def _distances():
    """Return the distances in km between all countries, in alphabetical order [countries, countries].

    The distance of a country to itself is NaN, so that every comparison with it is false.
    """
    table = store.fixed_pair_feature("distance_km")
    countries = pl.DataFrame({"origin": store.country_codes()})
    pairs = countries.join(countries.rename({"origin": "destination"}), how="cross")
    pairs = pairs.join(table, on=["origin", "destination"], how="left").sort("origin", "destination")
    known = pairs["distance_km"].fill_null(table["distance_km"].median())
    distances = known.to_numpy().reshape(len(countries), len(countries)).copy()
    np.fill_diagonal(distances, np.nan)
    return distances


def _weights(distances, same_direction):
    """Return how much the people of every country count between an origin and a destination.

    Args:
        distances: Distances in km, NaN on the diagonal [countries, countries].
        same_direction: If true, a country that is closer than the destination counts with
            (1 + cos(angle)) / 2, where the angle is between the directions to the two countries, as
            seen from the origin. It counts fully on the way and not at all in the opposite direction.

    Returns:
        Weights between 0 and 1 [origins, destinations, countries]. Countries that are not closer get 0.
    """
    closer = distances[:, None, :] < distances[:, :, None]  # [origins, destinations, countries]
    if not same_direction:
        return closer.astype(np.float64)
    # The angles follow from the three distances on a sphere.
    arcs = distances / EARTH_RADIUS_KM  # [countries, countries]
    to_destination = arcs[:, :, None]  # [origins, destinations, 1]
    to_country = arcs[:, None, :]  # [origins, 1, countries]
    between = arcs[None, :, :]  # [1, destinations, countries]
    cosines = np.cos(between) - np.cos(to_destination) * np.cos(to_country)
    cosines = cosines / (np.sin(to_destination) * np.sin(to_country))  # [origins, destinations, countries]
    return np.where(closer, (1 + np.clip(cosines, -1, 1)) / 2, 0)
