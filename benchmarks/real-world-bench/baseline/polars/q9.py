import polars as pl

df = (
    # pl.read_csv("../temp_data/weekly-london-cycles-db/data/*.csv")
    pl.read_csv("/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/cycle-station-predictions/weekly-london-cycles-db/data/*.csv")
    .with_columns(pl.col("query_time").str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M:%S%.f"))
    .with_columns(
        pl.col("query_time").dt.round("15m").alias("rounded_time"),
    )
    .with_columns(
        pl.col("lat").cast(pl.Float32),
        pl.col("lon").cast(pl.Float32),
        pl.col("bikes").cast(pl.Int32),
        pl.col("docks").cast(pl.Int32),
        pl.col("empty_docks").cast(pl.Int32),
        ((pl.col("docks") - pl.col("empty_docks")) / pl.col("docks")).alias("occupancy_ratio"),
    )
)

stations = df.unique(subset=["place_id", "lat", "lon"])
stat = stations.filter(pl.col("lat")>41.5)

min_lon, max_lon = stat['lon'].min(), stat['lon'].max()
min_lat, max_lat = stat['lat'].min(), stat['lat'].max()

print(f"Longitude range: {min_lon} to {max_lon}")
print(f"Latitude range: {min_lat} to {max_lat}")

import numpy as np
lon_buffer = (max_lon - min_lon) * 0.02
lat_buffer = (max_lat - min_lat) * 0.02

n_lon, n_lat = 4, 4
lon_bins = np.linspace(min_lon - lon_buffer,  max_lon + lon_buffer, n_lon)
lat_bins = np.linspace( min_lat - lat_buffer, max_lat + lat_buffer,  n_lat)

print(lon_bins, lat_bins)

lon_intervals = list(zip(lon_bins[:-1], lon_bins[1:]))
lat_intervals = list(zip(lat_bins[:-1], lat_bins[1:]))

legend_elements = []
legend_labels = []

for lat_interval, name in zip(lat_intervals, ['south', '', 'north']):
    for lon_interval, name2 in zip(lon_intervals, ['west', '', 'east']):
        filtered = stat.filter(
            pl.col("lon") > lon_interval[0]).filter(
            pl.col("lon") < lon_interval[1]).filter(
            pl.col("lat") > lat_interval[0]).filter(
            pl.col("lat") < lat_interval[1])
        if len(filtered) > 0:
            
            mean_lon = filtered['lon'].mean()
            mean_lat = filtered['lat'].mean()

            distances = filtered.with_columns(
                ((pl.col("lon") - mean_lon)**2 + (pl.col("lat") - mean_lat)**2).alias("distance")
            )
            
            closest, closest_lon, closest_lat = distances.sort("distance").select(pl.first("place_id", "lon", "lat")).row(0)