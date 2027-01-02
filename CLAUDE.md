# Deep Migration: rules for this repo

This repo is being rebuilt from scratch as a small framework for annual bilateral migration
forecasting. These rules apply to all new code. The old code is never a model for style or structure.

## Code

- Human readable first. No dense one-liners, no clever tricks, no safeguards nobody asked for.
- No assertion for everything, no fingerprinting or hashing layers, no manifests, no "scientific protocol".
  Validate user input once, where it enters, with a clear error message.
- Functions do one thing and stay under about 80 lines (soft limit). Never define a function inside a function.
- Every function, method and class has a clear, informative docstring.
- Clean OOP: small classes with one responsibility. Extending the framework means subclassing and registering.
- Imports go at the top of the module that needs them. Import modules, and only the ones that module uses.
- Vectorise wherever possible. No Python loops over rows, countries or corridors.
- Tests are minimal: one for building a dataset, one for tuning, one CLI smoke test. No test per function.

## Structure

- Main modules: models, data, registry, CLI (typer), reporting (includes visualisation).
- At most one level of submodules inside a main module.
- CLI commands: build a dataset from a CSV, tune models on it, train models on it, compare trained models, and explain
  which inputs the boosted trees rely on.
  Training and evaluation are separate steps.

## Data and modelling

- All table operations use the newest Polars. All artifacts are parquet.
- Input data has the OECD shape: ISO3 origin, ISO3 destination, year, inflow.
- Covariate (gravity) data is cached and committed, with explicit source fallbacks per variable and year.
- All covariate data is committed to the public repo, including DEMIG visa and World Religion Project data.
  The owner handles permissions for those two. Every source is credited in the data docs.
- Only use indicators their source still publishes. Drop retired ones.
- Money is inflation-adjusted (constant US$) or a share of GDP. Never feed a model current-US$ values.
- Train, validation and evaluation splits are always by year. Features for year Y use data up to Y-1 only.
- A dataset is one CSV plus one named year split. Another split is another dataset.
- A flow may cover a period of several years, also of unequal length. Flows are always migrants per year. How a
  covariate is summed up over a period is hard-coded once, for every dataset. A new country covariate needs a rule in
  `PERIOD_RULES`. Corridor covariates take the last known value.
- Corridor masks are built when the dataset is built, from training years only, never from evaluation years.
  They are saved with the dataset and applied in both training and evaluation. Their rules are documented.
- Never exclude a country by name. A corridor is left out only because a documented mask rule says so.
- Models learn from the earliest flows a dataset has. A covariate that starts later gets a neutral value until then, and
  a `<covariate>_known` column says so. Never fill it with later values.
- A flow that was not reported is missing, not zero. The previous flow is the last reported one.
- Models receive scaled inputs. One rule scales them for every model, with statistics of the years that model trains
  on, so every rolling evaluation year has its own. A model may ask for raw inputs instead, as the two Minakawa models
  with the inputs of the paper do.
- Every model in the package that has settings is tuned, also the gravity model. Models defined by users are not.
- The models in the package are methods in their own right. Do not call them baselines.
- Former states are split over present countries, in the training years only and in the proportions that the
  destination itself reports. This is a choice per dataset, never per model, because it changes the flows that all
  models learn from. The estimates are saved with the dataset. The rules are in docs/data.md.
- The project's own neural networks (Towers A/B/C, Fusion) are gone. torch-geometric stays.
- Everything runs on GPU when one is available, without code changes.
- Use the newest library versions. The one exception is PyTorch: it stays at 2.14.1 with CUDA 12.6, because newer
  releases need NVIDIA driver 580 and the GPU server has driver 570.

## Docs

- Brief, and about usage and data: how to run it, and exactly which data each model is fed.

## Repo

- The rebuild happens on a new branch of this repo. The thesis version is tagged first and stays reachable.
- GPU runs are tested by the owner on a GPU server; this laptop is CPU only.
