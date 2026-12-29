"""Draws the charts of a comparison and saves them as PNG files."""

import altair as alt
import polars as pl

# The reference model is dark, the best other models get a colour and the rest are grey.
REFERENCE_COLOUR = "#1f1f1f"
HIGHLIGHT_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#e87ba4", "#008300")
OTHER_COLOUR = "#b9b8ae"
OTHER_LABEL = "other models"
ERROR_COLOUR = "#000000"

# A value this many times the median is cut off, so that it does not flatten all the others.
OUTLIER_FACTOR = 2.5
# How much longer than the largest remaining bar a cut bar is drawn.
CUT_LENGTH = 1.2

TITLES = {"wape": "WAPE (lower is better)", "cpc": "CPC (higher is better)", "log_rmse": "Log RMSE (lower is better)"}
HIGHER_IS_BETTER = ("cpc",)

# How many inputs the chart of importances shows at most.
INPUTS_SHOWN = 25


def draw(table, reference, folder):
    """Save the charts `overall.png`, `years.png` and `events.png`.

    Classifiers have no WAPE, CPC or log RMSE, so they only appear in `events.png`. If all models
    are classifiers, only that chart is drawn.

    Args:
        table: The table of `metrics.metrics_table`.
        reference: Name of the reference model.
        folder: Folder to write to.
    """
    colours = model_colours(table, reference)
    if table.filter(pl.col("metric") == "wape")["mean"].count():
        save_chart(overall_chart(table, colours), folder / "overall.png")
        save_chart(years_chart(table, colours, reference), folder / "years.png")
    save_chart(events_chart(table, colours), folder / "events.png")


def save_chart(chart, path):
    """Write a chart as a PNG file with a white background and twice the screen resolution."""
    chart = chart.configure(background="white").configure_axis(labelLimit=260, labelFontSize=12)
    chart.configure_title(anchor="start", subtitleColor="#555555").save(path, scale_factor=2)


def model_colours(table, reference):
    """Choose one colour for every model, used in all charts.

    Args:
        table: The table of `metrics.metrics_table`.
        reference: Name of the reference model.

    Returns:
        A dict from model name to hex colour. The other models with the lowest overall WAPE are
        highlighted, as many as there are colours.
    """
    overall = table.filter(pl.col("scope") == "all", pl.col("metric") == "wape")
    ranked = overall.sort("mean", "model", nulls_last=True)["model"].to_list()
    ranked.remove(reference)
    colours = dict.fromkeys(ranked, OTHER_COLOUR)
    colours.update(zip(ranked, HIGHLIGHT_COLOURS))
    colours[reference] = REFERENCE_COLOUR
    return colours


def axis_limit(values):
    """Return the largest value that is not far above the others.

    Args:
        values: Series [values] without empty entries.
    """
    return values.filter(values <= OUTLIER_FACTOR * values.median()).max()


def add_bar_columns(rows, colours):
    """Add the colour of each model and the ends of its error bar, one standard deviation each way."""
    return rows.with_columns(
        pl.col("model").replace_strict(colours).alias("colour"),
        (pl.col("mean") - pl.col("sd")).alias("low"),
        (pl.col("mean") + pl.col("sd")).alias("high"),
    )


def overall_chart(table, colours):
    """Return the bars of WAPE, CPC and log RMSE over all evaluation years, one panel each."""
    overall = table.filter(pl.col("scope") == "all")
    panels = [overall_panel(overall, metric, colours) for metric in TITLES]
    title = alt.TitleParams(
        "All evaluation years",
        subtitle="Error bars: one standard deviation over seeds. A bar marked 'cut' is longer than shown.",
    )
    return alt.hconcat(*panels, spacing=30, title=title)


def overall_panel(overall, metric, colours):
    """Return the sorted bars of one metric.

    Args:
        overall: The rows of the metrics table with scope "all".
        metric: One of the names in `TITLES`.
        colours: Colour of every model.
    """
    # 1. Best model on top. Values far above the rest end at the limit and say so.
    rows = overall.filter(pl.col("metric") == metric, pl.col("mean").is_not_null())
    order = rows.sort("mean", descending=metric in HIGHER_IS_BETTER)["model"].to_list()
    limit = axis_limit(rows["mean"])
    cut = pl.col("mean") > limit
    shown = pl.when(cut).then(pl.lit(CUT_LENGTH * limit)).otherwise("mean")
    rows = add_bar_columns(rows, colours).with_columns(shown.alias("shown"))
    rows = rows.with_columns(pl.when(cut).then("shown").otherwise(pl.coalesce("high", "shown")).alias("text_at"))

    # 2. Bars, error bars and the value next to each bar
    base = alt.Chart(rows).encode(y=alt.Y("model:N", sort=order, title=None))
    scale = alt.Scale(domain=[0, 1.3 * rows["shown"].max()])
    bars = base.mark_bar().encode(
        x=alt.X("shown:Q", title=None, scale=scale), color=alt.Color("colour:N", scale=None)
    )
    errors = base.transform_filter(f"isValid(datum.sd) && datum.mean <= {limit}")
    errors = errors.mark_errorbar(ticks=True, color=ERROR_COLOUR).encode(x=alt.X("low:Q", title=None), x2="high:Q")
    label = f"format(datum.mean, '.3f') + (datum.mean > {limit} ? ' (cut)' : '')"
    texts = base.transform_calculate(label=label).mark_text(align="left", dx=4)
    texts = texts.encode(x="text_at:Q", text="label:N")
    return (bars + errors + texts).properties(title=TITLES[metric], width=230, height=alt.Step(22))


def years_chart(table, colours, reference):
    """Return the lines of WAPE and CPC per evaluation year."""
    per_year = table.filter(pl.col("scope") == "year")
    panels = [years_panel(per_year, metric, colours, reference) for metric in ("wape", "cpc")]
    return alt.hconcat(*panels, spacing=30)


def years_panel(per_year, metric, colours, reference):
    """Return the lines of one metric, with the grey models behind the highlighted ones.

    Args:
        per_year: The rows of the metrics table with scope "year".
        metric: "wape" or "cpc".
        colours: Colour of every model.
        reference: Name of the reference model, drawn thicker.
    """
    # 1. Grey models share one legend entry
    grey = [name for name, colour in colours.items() if colour == OTHER_COLOUR]
    rows = per_year.filter(pl.col("metric") == metric, pl.col("mean").is_not_null())
    is_grey = pl.col("model").is_in(grey)
    rows = rows.with_columns(pl.when(is_grey).then(pl.lit(OTHER_LABEL)).otherwise("model").alias("label"))
    legend = {name: colour for name, colour in colours.items() if name in rows["model"] and name not in grey}
    if rows["model"].is_in(grey).any():
        legend[OTHER_LABEL] = OTHER_COLOUR

    # 2. Lines that leave the scale are named in the subtitle
    limit = axis_limit(rows["mean"])
    hidden = rows.filter(pl.col("mean") > limit)["model"].unique().sort().to_list()
    subtitle = f"Off the scale in some years: {', '.join(hidden)}" if hidden else ""
    scale = alt.Scale(domain=[0.9 * rows["mean"].min(), 1.05 * limit], nice=False)

    # 3. Draw the grey lines first
    encoding = {
        "x": alt.X("year:O", title="Year", axis=alt.Axis(labelAngle=0)),
        "y": alt.Y("mean:Q", title=None, scale=scale),
        "color": alt.Color(
            "label:N",
            scale=alt.Scale(domain=list(legend), range=list(legend.values())),
            legend=alt.Legend(orient="bottom", title=None, columns=4, labelLimit=260, labelFontSize=12),
        ),
        "detail": "model:N",
    }
    width = alt.condition(alt.datum.model == reference, alt.value(3.5), alt.value(2))
    layers = [
        alt.Chart(rows.filter(part)).mark_line(point=True, clip=True).encode(**encoding, strokeWidth=width)
        for part in (is_grey, ~is_grey)
    ]
    title = alt.TitleParams(TITLES[metric], subtitle=subtitle)
    return alt.layer(*layers).properties(title=title, width=420, height=320)


def events_chart(table, colours):
    """Return the grouped bars of surge and decline F1 over all evaluation years."""
    # 1. One bar per model and direction, sorted by surge F1
    rows = table.filter(pl.col("scope") == "all", pl.col("metric").is_in(["surge_f1", "decline_f1"]))
    rows = rows.filter(pl.col("mean").is_not_null())
    order = rows.filter(pl.col("metric") == "surge_f1").sort("mean", descending=True)["model"].to_list()
    rows = add_bar_columns(rows, colours).with_columns(
        pl.col("metric").replace_strict({"surge_f1": "Surge", "decline_f1": "Decline"}).alias("direction"),
    )
    rows = rows.with_columns(pl.coalesce("high", "mean").alias("text_at"))

    # 2. The colour names the model, the shade the direction
    directions = ["Surge", "Decline"]
    base = alt.Chart(rows).encode(
        y=alt.Y("model:N", sort=order, title=None),
        yOffset=alt.YOffset("direction:N", sort=directions),
    )
    shade = alt.Opacity(
        "direction:N",
        scale=alt.Scale(domain=directions, range=[1, 0.5]),
        legend=alt.Legend(title=None, orient="top", symbolType="square", symbolFillColor="#444444"),
    )
    axis_title = "F1 (higher is better)"
    bars = base.mark_bar().encode(
        x=alt.X("mean:Q", title=axis_title, scale=alt.Scale(domainMin=0)),
        color=alt.Color("colour:N", scale=None),
        opacity=shade,
    )
    errors = base.transform_filter("isValid(datum.sd)").mark_errorbar(ticks=True, color=ERROR_COLOUR)
    errors = errors.encode(x=alt.X("low:Q", title=axis_title), x2="high:Q")
    texts = base.mark_text(align="left", dx=4, fontSize=10)
    texts = texts.encode(x="text_at:Q", text=alt.Text("mean:Q", format=".2f"))
    title = alt.TitleParams("Surges and declines, all evaluation years")
    return (bars + errors + texts).properties(title=title, width=500, height=alt.Step(14))


def importance_chart(importance):
    """Return one bar per input, for the inputs that move the forecasts most.

    Args:
        importance: Table with `input` and `importance`, the largest importance first.
    """
    # 1. Sorted bars with their numbers
    rows = importance.head(INPUTS_SHOWN)  # [inputs_shown, 2]
    base = alt.Chart(rows).encode(y=alt.Y("input:N", sort=rows["input"].to_list(), title=None))
    axis_title = "Mean absolute SHAP value, in log(1 + flow)"
    scale = alt.Scale(domain=[0, 1.1 * rows["importance"].max()], nice=False)  # room for the last number
    bars = base.mark_bar(color=HIGHLIGHT_COLOURS[0]).encode(x=alt.X("importance:Q", title=axis_title, scale=scale))
    texts = base.mark_text(align="left", dx=4).encode(x="importance:Q", text=alt.Text("importance:Q", format=".4f"))

    # 2. The title says the unit and what a bar means
    title = alt.TitleParams(
        "Which inputs move the forecasts of the boosted trees",
        subtitle=[
            "Bar: how far the input moves the forecast change in log(1 + flow),",
            f"up or down, on average over corridors and years. The {len(rows)} largest inputs.",
            "past_flows: the flows of the five years before, counted together.",
        ],
    )
    return (bars + texts).properties(title=title, width=500, height=alt.Step(20))
