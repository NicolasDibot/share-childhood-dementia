"""
Build publication-style choropleth maps for childhood PAF results.

Inputs are the W7-weighted country PAF summaries produced by
``paf_w7wt_country_groups.py``. The script uses Natural Earth GeoJSON geometry
and draws the maps directly with matplotlib, avoiding a geopandas dependency.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Iterable

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
SUMMARY_PATH = OUT_DIR / "paf_w7wt_significant_only_country_summary.csv"
GROUP_SUMMARY_PATH = OUT_DIR / "paf_w7wt_significant_only_country_group_summary.csv"
NATURAL_EARTH_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_50m_admin_0_countries.geojson"
)

NAME_MAP = {
    "Czechia": "Czech Republic",
}

MAIN_EXTENT = (-11.5, 31.5, 34.0, 71.5)
ISRAEL_EXTENT = (34.0, 36.2, 29.0, 33.8)
ISRAEL_INSET_BOUNDS = [0.885, 0.01, 0.105, 0.13]


def _load_geojson() -> dict:
    try:
        response = subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "30",
                NATURAL_EARTH_URL,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(response.stdout)
    except FileNotFoundError:
        with urllib.request.urlopen(NATURAL_EARTH_URL, timeout=30) as response:
            return json.load(response)


def _iter_exteriors(geometry: dict) -> Iterable[list[list[float]]]:
    if geometry["type"] == "Polygon":
        if geometry["coordinates"]:
            yield geometry["coordinates"][0]
    elif geometry["type"] == "MultiPolygon":
        for polygon in geometry["coordinates"]:
            if polygon:
                yield polygon[0]


def _bbox(coords: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in coords]
    ys = [point[1] for point in coords]
    return min(xs), max(xs), min(ys), max(ys)


def _intersects(
    coords: list[list[float]], extent: tuple[float, float, float, float]
) -> bool:
    min_x, max_x, min_y, max_y = _bbox(coords)
    x0, x1, y0, y1 = extent
    return max_x >= x0 and min_x <= x1 and max_y >= y0 and min_y <= y1


def _load_features() -> list[tuple[str, str, list[list[float]]]]:
    geojson = _load_geojson()
    features: list[tuple[str, str, list[list[float]]]] = []
    for feature in geojson["features"]:
        props = feature["properties"]
        admin = props.get("ADMIN") or props.get("NAME")
        country = NAME_MAP.get(admin, admin)
        continent = props.get("CONTINENT")
        for exterior in _iter_exteriors(feature["geometry"]):
            features.append((country, continent, exterior))
    return features


def _load_values() -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY_PATH)
    pivot = summary.pivot_table(
        index="Stratum",
        columns="PAF group",
        values="Adjusted weighted PAF (%)",
        aggfunc="first",
    ).reset_index()
    pivot = pivot.rename(
        columns={
            "Stratum": "Country",
            "Early life": "Childhood adjusted PAF (%)",
            "Adulthood": "Adulthood adjusted PAF (%)",
            "Total": "Total adjusted PAF (%)",
        }
    )
    pivot["Childhood share of total PAF (%)"] = (
        pivot["Childhood adjusted PAF (%)"] / pivot["Total adjusted PAF (%)"] * 100
    )
    pivot = pivot.sort_values("Childhood adjusted PAF (%)", ascending=False)
    pivot.to_csv(
        OUT_DIR / "paf_w7wt_significant_only_childhood_map_values.csv", index=False
    )
    return pivot


def _load_country_group_values() -> pd.DataFrame:
    summary = pd.read_csv(GROUP_SUMMARY_PATH)
    pivot = summary.pivot_table(
        index=["Stratum", "Countries"],
        columns="PAF group",
        values="Adjusted weighted PAF (%)",
        aggfunc="first",
    ).reset_index()
    pivot = pivot.rename(
        columns={
            "Stratum": "Country group",
            "Early life": "Childhood adjusted PAF (%)",
            "Adulthood": "Adulthood adjusted PAF (%)",
            "Total": "Total adjusted PAF (%)",
        }
    )
    pivot["Childhood share of total PAF (%)"] = (
        pivot["Childhood adjusted PAF (%)"] / pivot["Total adjusted PAF (%)"] * 100
    )

    rows: list[dict[str, object]] = []
    for _, row in pivot.iterrows():
        countries = [country.strip() for country in str(row["Countries"]).split(",")]
        for country in countries:
            rows.append(
                {
                    "Country group": row["Country group"],
                    "Country": country,
                    "Total adjusted PAF (%)": float(row["Total adjusted PAF (%)"]),
                    "Childhood adjusted PAF (%)": float(
                        row["Childhood adjusted PAF (%)"]
                    ),
                    "Childhood share of total PAF (%)": float(
                        row["Childhood share of total PAF (%)"]
                    ),
                }
            )
    group_country_df = pd.DataFrame(rows).sort_values(["Country group", "Country"])
    group_country_df.to_csv(
        OUT_DIR / "paf_w7wt_significant_only_childhood_country_group_map_values.csv",
        index=False,
    )
    return group_country_df


def _collections_for_extent(
    features: list[tuple[str, str, list[list[float]]]],
    values: dict[str, float],
    extent: tuple[float, float, float, float],
    exclude: set[str] | None = None,
) -> tuple[list[Polygon], list[Polygon], list[float]]:
    exclude = exclude or set()
    background: list[Polygon] = []
    foreground: list[Polygon] = []
    foreground_values: list[float] = []

    for country, continent, exterior in features:
        if country in exclude or not _intersects(exterior, extent):
            continue
        if continent != "Europe" and country not in values:
            continue

        polygon = Polygon(exterior, closed=True)
        if country in values:
            foreground.append(polygon)
            foreground_values.append(values[country])
        else:
            background.append(polygon)

    return background, foreground, foreground_values


def _draw_map(
    ax: Axes,
    features: list[tuple[str, str, list[list[float]]]],
    values: dict[str, float],
    norm: Normalize,
    cmap,
    title: str,
    subtitle: str,
    colorbar_label: str,
    show_israel_inset: bool,
    show_israel_value: bool,
) -> PatchCollection:
    ax.set_facecolor("#f8f8f8")
    bg, fg, vals = _collections_for_extent(
        features, values, MAIN_EXTENT, exclude={"Israel"}
    )
    ax.add_collection(
        PatchCollection(
            bg, facecolor="#e6e6e6", edgecolor="white", linewidth=0.35, zorder=1
        )
    )
    fg_collection = PatchCollection(
        fg, cmap=cmap, norm=norm, edgecolor="#333333", linewidth=0.45, zorder=2
    )
    fg_collection.set_array(pd.Series(vals, dtype="float64").to_numpy())
    ax.add_collection(fg_collection)

    ax.set_xlim(MAIN_EXTENT[0], MAIN_EXTENT[1])
    ax.set_ylim(MAIN_EXTENT[2], MAIN_EXTENT[3])
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, weight="bold", pad=8)
    ax.text(
        0.5,
        0.984,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        color="#333333",
    )

    if show_israel_inset:
        inset = ax.inset_axes(ISRAEL_INSET_BOUNDS)
        inset.set_facecolor("#f8f8f8")
        bg_i, fg_i, vals_i = _collections_for_extent(features, values, ISRAEL_EXTENT)
        inset.add_collection(
            PatchCollection(
                bg_i, facecolor="#e6e6e6", edgecolor="white", linewidth=0.3, zorder=1
            )
        )
        fg_i_collection = PatchCollection(
            fg_i, cmap=cmap, norm=norm, edgecolor="#333333", linewidth=0.45, zorder=2
        )
        fg_i_collection.set_array(pd.Series(vals_i, dtype="float64").to_numpy())
        inset.add_collection(fg_i_collection)
        inset.set_xlim(ISRAEL_EXTENT[0], ISRAEL_EXTENT[1])
        inset.set_ylim(ISRAEL_EXTENT[2], ISRAEL_EXTENT[3])
        inset.set_aspect("equal", adjustable="box")
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_edgecolor("#666666")
            spine.set_linewidth(0.5)
        inset.text(
            0.5,
            1.04,
            "Israel",
            transform=inset.transAxes,
            ha="center",
            va="bottom",
            fontsize=7,
        )
        if show_israel_value:
            text = inset.text(
                35.05,
                31.6,
                f"{values['Israel']:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                weight="bold",
                color="#1b1b1b",
                zorder=3,
            )
            text.set_path_effects([pe.withStroke(linewidth=1.6, foreground="white")])

    colorbar = ax.figure.colorbar(fg_collection, ax=ax, fraction=0.042, pad=0.02)
    colorbar.set_label(colorbar_label, fontsize=8.5)
    colorbar.ax.tick_params(labelsize=8)
    return fg_collection


def _save_single_map(
    features: list[tuple[str, str, list[list[float]]]],
    values: dict[str, float],
    filename_stem: str,
    title: str,
    subtitle: str,
    colorbar_label: str,
    cmap_name: str = "YlOrRd",
    show_israel_inset: bool = True,
    show_israel_value: bool = True,
) -> None:
    cmap = plt.get_cmap(cmap_name)
    norm = Normalize(vmin=min(values.values()), vmax=max(values.values()))
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    fig.patch.set_facecolor("white")
    _draw_map(
        ax,
        features,
        values,
        norm,
        cmap,
        title,
        subtitle,
        colorbar_label,
        show_israel_inset,
        show_israel_value,
    )
    fig.text(
        0.02,
        0.018,
        "Values are W7-weighted adjusted PAF estimates. Geometry: Natural Earth 1:50m.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )
    fig.savefig(OUT_DIR / f"{filename_stem}.png", dpi=450, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{filename_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _save_two_panel(
    features: list[tuple[str, str, list[list[float]]]],
    childhood_values: dict[str, float],
    share_values: dict[str, float],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.6))
    fig.patch.set_facecolor("white")

    _draw_map(
        axes[0],
        features,
        childhood_values,
        Normalize(
            vmin=min(childhood_values.values()), vmax=max(childhood_values.values())
        ),
        plt.get_cmap("YlOrRd"),
        "Childhood adjusted PAF",
        "Absolute contribution of significant childhood factors",
        "Adjusted PAF (%)",
        show_israel_inset=True,
        show_israel_value=False,
    )
    _draw_map(
        axes[1],
        features,
        share_values,
        Normalize(vmin=min(share_values.values()), vmax=max(share_values.values())),
        plt.get_cmap("YlGnBu"),
        "Childhood share of total PAF",
        "Relative contribution of childhood factors",
        "Share of total PAF (%)",
        show_israel_inset=True,
        show_israel_value=False,
    )
    fig.suptitle(
        "Childhood contribution to population attributable fractions",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.018,
        "Values use W7 personal weights and adjusted PAFs with communality correction. Geometry: Natural Earth 1:50m.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )
    fig.savefig(
        OUT_DIR / "paf_w7wt_significant_only_childhood_maps_2panel_publication.png",
        dpi=450,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "paf_w7wt_significant_only_childhood_maps_2panel_publication.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_three_panel(
    features: list[tuple[str, str, list[list[float]]]],
    value_sets: list[dict[str, float]],
    filename_stem: str,
    figure_title: str,
    panel_titles: list[str],
    panel_subtitles: list[str],
    colorbar_labels: list[str],
    cmap_names: list[str],
    show_israel_inset: bool,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.5))
    fig.patch.set_facecolor("white")

    for ax, values, title, subtitle, colorbar_label, cmap_name in zip(
        axes,
        value_sets,
        panel_titles,
        panel_subtitles,
        colorbar_labels,
        cmap_names,
        strict=True,
    ):
        _draw_map(
            ax,
            features,
            values,
            Normalize(vmin=min(values.values()), vmax=max(values.values())),
            plt.get_cmap(cmap_name),
            title,
            subtitle,
            colorbar_label,
            show_israel_inset=show_israel_inset,
            show_israel_value=False,
        )

    fig.suptitle(figure_title, fontsize=14, weight="bold")
    fig.text(
        0.02,
        0.018,
        "Values use W7 personal weights and adjusted PAFs with communality correction. Geometry: Natural Earth 1:50m.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )
    fig.savefig(OUT_DIR / f"{filename_stem}.png", dpi=450, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{filename_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    values_df = _load_values()
    group_values_df = _load_country_group_values()
    features = _load_features()
    total_values = dict(zip(values_df["Country"], values_df["Total adjusted PAF (%)"]))
    childhood_values = dict(
        zip(values_df["Country"], values_df["Childhood adjusted PAF (%)"])
    )
    adulthood_values = dict(
        zip(values_df["Country"], values_df["Adulthood adjusted PAF (%)"])
    )
    share_values = dict(
        zip(values_df["Country"], values_df["Childhood share of total PAF (%)"])
    )
    group_total_values = dict(
        zip(group_values_df["Country"], group_values_df["Total adjusted PAF (%)"])
    )
    group_childhood_values = dict(
        zip(group_values_df["Country"], group_values_df["Childhood adjusted PAF (%)"])
    )
    group_share_values = dict(
        zip(
            group_values_df["Country"],
            group_values_df["Childhood share of total PAF (%)"],
        )
    )

    _save_single_map(
        features,
        total_values,
        "paf_w7wt_significant_only_europe_map_publication",
        "Total adjusted PAF by country",
        "W7-weighted target population; significant risk factors from the full model",
        "Adjusted total PAF (%)",
    )
    _save_single_map(
        features,
        childhood_values,
        "paf_w7wt_significant_only_childhood_europe_map_publication",
        "Childhood adjusted PAF by country",
        "W7-weighted target population; significant childhood factors from the full model",
        "Adjusted childhood PAF (%)",
    )
    _save_single_map(
        features,
        share_values,
        "paf_w7wt_significant_only_childhood_share_europe_map_publication",
        "Childhood share of total PAF by country",
        "W7-weighted target population; significant factors from the full model",
        "Childhood share of total PAF (%)",
        cmap_name="YlGnBu",
    )
    _save_two_panel(features, childhood_values, share_values)
    _save_single_map(
        features,
        group_childhood_values,
        "paf_w7wt_significant_only_childhood_country_group_europe_map_publication",
        "Childhood adjusted PAF by country group",
        "W7-weighted target population; countries coloured by regional group estimate",
        "Adjusted childhood PAF (%)",
        show_israel_inset=False,
        show_israel_value=False,
    )
    _save_three_panel(
        features,
        [total_values, childhood_values, share_values],
        "paf_w7wt_significant_only_country_3maps_publication",
        "Country-specific population attributable fractions",
        [
            "Total adjusted PAF",
            "Childhood adjusted PAF",
            "Childhood share of total PAF",
        ],
        [
            "All significant risk factors",
            "Significant childhood factors only",
            "Childhood PAF divided by total PAF",
        ],
        ["Adjusted total PAF (%)", "Adjusted childhood PAF (%)", "Childhood share (%)"],
        ["YlOrRd", "YlOrRd", "YlGnBu"],
        show_israel_inset=True,
    )
    _save_three_panel(
        features,
        [childhood_values, adulthood_values, total_values],
        "paf_w7wt_significant_only_country_childhood_adult_total_3maps_publication",
        "Country-specific population attributable fractions",
        ["Childhood adjusted PAF", "Adulthood adjusted PAF", "Total adjusted PAF"],
        [
            "Significant childhood factors only",
            "Significant adulthood factors only",
            "All significant risk factors",
        ],
        [
            "Adjusted childhood PAF (%)",
            "Adjusted adulthood PAF (%)",
            "Adjusted total PAF (%)",
        ],
        ["Reds", "Blues", "Purples"],
        show_israel_inset=True,
    )
    _save_three_panel(
        features,
        [group_total_values, group_childhood_values, group_share_values],
        "paf_w7wt_significant_only_country_group_3maps_publication",
        "Country-group population attributable fractions",
        [
            "Total adjusted PAF",
            "Childhood adjusted PAF",
            "Childhood share of total PAF",
        ],
        [
            "Countries coloured by regional group estimate",
            "Countries coloured by regional group estimate",
            "Childhood PAF divided by total PAF within group",
        ],
        ["Adjusted total PAF (%)", "Adjusted childhood PAF (%)", "Childhood share (%)"],
        ["YlOrRd", "YlOrRd", "YlGnBu"],
        show_israel_inset=False,
    )

    print(values_df.to_string(index=False))


if __name__ == "__main__":
    main()
