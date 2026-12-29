"""Radiation models: people move to the nearest place that offers them more, so what counts is who lives closer."""

import polars as pl

from deep_migration import registry
from deep_migration.models import base


@registry.register_model("radiation_model")
class RadiationModel(base.MigrationModel):
    """The radiation model of Simini et al. (2012). It has no settings and learns nothing.

    With m the population and s the number of people closer to origin i than destination j, the share
    of the migrants from i who go to j is proportional to m_i m_j / ((m_i + s)(m_i + m_j + s)). The
    shares of an origin add up to 1 over its active corridors. The model needs to know how many
    migrants leave an origin. That is not known in advance, so it is last year's number over the same
    corridors.

    Attributes:
        people_closer: The covariate that holds s.
    """

    uses_seed = False
    scaled_inputs = False
    people_closer = "people_closer"
    pair_features = (people_closer,)
    country_features = ("population",)

    def fit(self, train, seed):
        """Do nothing.

        Args:
            train: Not used.
            seed: Not used.
        """

    def predict(self, rows):
        """Spread last year's migrants of every origin over its destinations.

        Args:
            rows: Table with all active corridors of a year, with `previous_flow_1`,
                `origin_population`, `destination_population` and the people closer.

        Returns:
            Migrants [rows].
        """
        origin = pl.col("origin_population")
        destination = pl.col("destination_population")
        closer = pl.col(self.people_closer)
        weight = origin * destination / ((origin + closer) * (origin + destination + closer))
        migrants = pl.col("previous_flow_1").sum().over("origin", "year")
        return rows.select(migrants * weight / weight.sum().over("origin", "year")).to_series().to_numpy()  # [rows]


@registry.register_model("radiation_model_directional")
class DirectionalRadiationModel(RadiationModel):
    """The radiation model of Kluge et al. (2022), in which the direction matters.

    People who live closer count fully if they are on the way to the destination, less the further
    they are from that direction, and not at all if they are in the opposite one. The paper scales all
    flows together to one known total. Here every origin keeps last year's number, as in `RadiationModel`.
    """

    people_closer = "people_closer_same_direction"
    pair_features = (people_closer,)
