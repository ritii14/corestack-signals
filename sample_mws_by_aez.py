"""
Sample 5 random MWS UIDs from each Agro-Ecological Zone (AEZ).

Requirements:
    pip install earthengine-api geopandas shapely pandas matplotlib

Before running:
    1. Authenticate Earth Engine if needed: earthengine authenticate
    2. Update EE_PROJECT if needed.
    3. Ensure your local GeoJSON files are in MWS_FOLDER.

Outputs:
    aez_mws_sample.csv
    aez_mws_availability_summary.csv
    aez_no_or_insufficient_mws.geojson
    aez_coverage_map.png
"""

from pathlib import Path
import random
import sys

import ee
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

# -------------------- CONFIGURATION --------------------

MWS_FOLDER = Path("/mnt/d/R/project/sem7")
EE_PROJECT = "riti-483509"
AEZ_ASSET = "projects/ext-datasets/assets/datasets/Agro_Ecological_Zones"
AEZ_NAME_COLUMN = "physio_reg"
UID_CANDIDATES = ["uid", "UID", "mws_id", "mws_uid", "MWS_UID"]
SAMPLE_SIZE = 3
RANDOM_SEED = 42

OUTPUT_SAMPLE = MWS_FOLDER / "aez_mws_sample.csv"
OUTPUT_SUMMARY = MWS_FOLDER / "aez_mws_availability_summary.csv"
OUTPUT_MISSING_GEOJSON = MWS_FOLDER / "aez_no_or_insufficient_mws.geojson"
OUTPUT_MAP = MWS_FOLDER / "aez_coverage_map.png"

# ------------------------------------------------------


def initialize_earth_engine():
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception:
        print("Earth Engine initialization failed; attempting authentication...")
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT)


def get_aez_boundaries():
    """Download AEZ features and geometries from Earth Engine."""
    fc = ee.FeatureCollection(AEZ_ASSET)
    features = fc.getInfo().get("features", [])

    records = []
    for feature in features:
        props = feature.get("properties", {})
        geom = feature.get("geometry")
        name = props.get(AEZ_NAME_COLUMN)

        if not name or not geom:
            continue

        records.append({
            "aez_name": str(name),
            "geometry": shape(geom),
        })

    if not records:
        raise RuntimeError(
            f"No AEZ features with '{AEZ_NAME_COLUMN}' and geometry "
            f"were returned from {AEZ_ASSET}."
        )

    aez_gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    # Merge multiple features sharing the same AEZ label into one boundary.
    aez_gdf = aez_gdf.dissolve(by="aez_name", as_index=False)
    return aez_gdf


def find_uid_column(gdf, file_path):
    # GeoJSON property names may vary in case.
    lower_to_actual = {str(c).lower(): c for c in gdf.columns}
    for candidate in UID_CANDIDATES:
        actual = lower_to_actual.get(candidate.lower())
        if actual is not None:
            return actual
    raise ValueError(
        f"No UID-like property found in {file_path.name}. "
        f"Properties: {list(gdf.columns)}. "
        f"Set UID_CANDIDATES to match your GeoJSON."
    )


def load_local_mws():
    """Load MWS polygons from all matching GeoJSON files."""
    files = sorted(MWS_FOLDER.glob("*_mws_layers_features.*json"))
    if not files:
        raise FileNotFoundError(
            f"No '*_mws_layers_features.geojson' files found in {MWS_FOLDER}"
        )

    all_frames = []
    for file_path in files:
        try:
            gdf = gpd.read_file(file_path)
            if gdf.empty:
                print(f"Warning: empty GeoJSON: {file_path.name}")
                continue

            uid_col = find_uid_column(gdf, file_path)
            gdf = gdf[[uid_col, "geometry"]].copy()
            gdf = gdf.rename(columns={uid_col: "uid"})
            gdf["uid"] = gdf["uid"].astype(str)
            gdf["source_file"] = file_path.name
            gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]

            if gdf.crs is None:
                print(
                    f"Warning: {file_path.name} has no CRS; assuming EPSG:4326."
                )
                gdf = gdf.set_crs("EPSG:4326")
            else:
                gdf = gdf.to_crs("EPSG:4326")

            all_frames.append(gdf)
            print(f"Loaded {len(gdf)} MWS features from {file_path.name}")
        except Exception as exc:
            print(f"Warning: skipping {file_path.name}: {exc}")

    if not all_frames:
        raise RuntimeError("Could not load any usable MWS GeoJSON files.")

    mws = pd.concat(all_frames, ignore_index=True)
    mws = gpd.GeoDataFrame(mws, geometry="geometry", crs="EPSG:4326")
    # UIDs are unique across files, so no UID-based deduplication is needed.
    mws = mws.reset_index(drop=True)
    return mws


def sample_by_aez(aez_gdf, mws_gdf):
    """Intersect each AEZ with MWS polygons and sample distinct UIDs."""
    rng = random.Random(RANDOM_SEED)
    samples = []
    summary = []
    insufficient_geometries = []

    # Spatial index speeds up candidate lookup.
    try:
        spatial_index = mws_gdf.sindex
    except Exception:
        spatial_index = None

    for _, aez in aez_gdf.iterrows():
        aez_name = aez["aez_name"]
        aez_geom = aez.geometry

        if spatial_index is not None:
            candidate_idx = list(spatial_index.intersection(aez_geom.bounds))
            candidates = mws_gdf.iloc[candidate_idx]
        else:
            candidates = mws_gdf

        intersecting = []
        for _, mws_row in candidates.iterrows():
            geom = mws_row.geometry
            if geom is not None and not geom.is_empty and geom.intersects(aez_geom):
                intersecting.append({
                    "uid": str(mws_row["uid"]),
                    "source_file": mws_row["source_file"],
                    "geometry": geom,
                })

        # One UID counts once within each AEZ.
        unique = {}
        for item in intersecting:
            unique.setdefault(item["uid"], item)

        available = list(unique.values())
        count = len(available)
        selected = rng.sample(available, min(SAMPLE_SIZE, count)) if count else []

        if count == 0:
            status = "NO_MWSES"
        elif count < SAMPLE_SIZE:
            status = "FEWER_THAN_5"
        else:
            status = "OK"

        summary.append({
            "aez_name": aez_name,
            "available_mws_count": count,
            "sampled_count": len(selected),
            "status": status,
        })

        for item in selected:
            samples.append({
                "aez_name": aez_name,
                "uid": item["uid"],
                "source_file": item["source_file"],
                "available_mws_count": count,
            })

        if count < SAMPLE_SIZE:
            insufficient_geometries.append({
                "aez_name": aez_name,
                "available_mws_count": count,
                "status": status,
                "geometry": aez_geom,
            })

        print(
            f"{aez_name}: available={count}, sampled={len(selected)}, "
            f"status={status}"
        )

    insufficient_gdf = gpd.GeoDataFrame(
        insufficient_geometries,
        geometry="geometry",
        crs=aez_gdf.crs,
    ) if insufficient_geometries else gpd.GeoDataFrame(
        columns=["aez_name", "available_mws_count", "status", "geometry"],
        geometry="geometry",
        crs=aez_gdf.crs,
    )

    return pd.DataFrame(samples), pd.DataFrame(summary), insufficient_gdf


def make_map(aez_gdf, summary_df, insufficient_gdf):
    """Save a map showing all AEZs and highlighting insufficient coverage."""
    plot_aez = aez_gdf.merge(summary_df, on="aez_name", how="left")

    fig, ax = plt.subplots(figsize=(14, 12))
    plot_aez.plot(
        ax=ax,
        color="#e6e6e6",
        edgecolor="#555555",
        linewidth=0.7,
    )

    if not insufficient_gdf.empty:
        insufficient_gdf.plot(
            ax=ax,
            color="#e6194b",
            edgecolor="#8b0000",
            linewidth=1.2,
            alpha=0.75,
        )

    ax.set_title(
        "Agro-Ecological Zones: MWS Availability\n"
        "Red = fewer than 5 available MWSes (including none)",
        fontsize=14,
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(OUTPUT_MAP, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    if not MWS_FOLDER.exists():
        raise FileNotFoundError(f"MWS folder does not exist: {MWS_FOLDER}")

    initialize_earth_engine()
    print("Fetching AEZ boundaries from Earth Engine...")
    aez_gdf = get_aez_boundaries()

    print(f"Loading local MWS GeoJSON files from {MWS_FOLDER}...")
    mws_gdf = load_local_mws()
    print(f"Loaded {len(mws_gdf)} MWS features across all files.")

    print("\nIntersecting MWSes with AEZs and sampling...")
    samples_df, summary_df, insufficient_gdf = sample_by_aez(
        aez_gdf, mws_gdf
    )

    samples_df.to_csv(OUTPUT_SAMPLE, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    if not insufficient_gdf.empty:
        insufficient_gdf.to_file(OUTPUT_MISSING_GEOJSON, driver="GeoJSON")
    else:
        # Remove stale output from a previous run if present.
        if OUTPUT_MISSING_GEOJSON.exists():
            OUTPUT_MISSING_GEOJSON.unlink()

    make_map(aez_gdf, summary_df, insufficient_gdf)

    print("\n" + "=" * 72)
    print("AEZs WITH NO AVAILABLE MWSES")
    print("=" * 72)
    no_mws = summary_df[summary_df["available_mws_count"] == 0]
    if no_mws.empty:
        print("None — every AEZ intersects at least one available MWS.")
    else:
        for name in no_mws["aez_name"]:
            print(f"- {name}")

    print("\n" + "=" * 72)
    print("AEZs WITH FEWER THAN 5 AVAILABLE MWSES")
    print("=" * 72)
    fewer = summary_df[summary_df["available_mws_count"] < SAMPLE_SIZE]
    if fewer.empty:
        print("None — every AEZ has at least 5 available MWSes.")
    else:
        print(fewer[["aez_name", "available_mws_count", "sampled_count", "status"]]
              .to_string(index=False))

    print("\nSaved outputs:")
    print(f"  Samples:             {OUTPUT_SAMPLE}")
    print(f"  Availability summary:{OUTPUT_SUMMARY}")
    if OUTPUT_MISSING_GEOJSON.exists():
        print(f"  Insufficient AEZs:   {OUTPUT_MISSING_GEOJSON}")
    print(f"  Coverage map:        {OUTPUT_MAP}")


if __name__ == "__main__":
    main()
