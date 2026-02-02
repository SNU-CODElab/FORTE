import polars as pl
from datetime import datetime, date

un = pl.scan_csv("/data/yoonhochoi/rw_data_analysis/lazy_polars/nb_cloned_repos/eda-polars-way/data/un_basic.csv", try_parse_dates=True)
forest_area = pl.scan_csv("/data/yoonhochoi/rw_data_analysis/lazy_polars/nb_cloned_repos/eda-polars-way/data/our_world_in_data/forest-area-km.csv")
weather = pl.scan_parquet("/data/yoonhochoi/rw_data_analysis/lazy_polars/nb_cloned_repos/eda-polars-way/data/prague-meteostat.parquet")

cities = pl.scan_parquet("/data/yoonhochoi/rw_data_analysis/lazy_polars/nb_cloned_repos/eda-polars-way/data/worldcities.parquet")
print(cities.collect())

sorted_population = un.sort("population")
ten_smallest = sorted_population.head(10).collect()

print(un.with_columns(
    membership_in_years = (
        (date.today() - un.collect()["admission_date"]).dt.total_days() // 365.25).cast(pl.Int64)
).collect())

el_source = pl.scan_csv("/data/yoonhochoi/rw_data_analysis/lazy_polars/nb_cloned_repos/eda-polars-way/data/our_world_in_data/electricity-source.csv", infer_schema_length=5000)
el_source_czechia = el_source.filter(country="Czechia")
print(el_source_czechia.collect())

first_date = un.collect()["admission_date"].min()
founding_members =  un.filter(admission_date = first_date).collect()
print(founding_members)

print(forest_area.group_by("Entity").agg(
    area_first=pl.col("Forest area").first().alias("area_first"),
    area_last=pl.col("Forest area").last(),
    area_diff=pl.col("Forest area").last() - pl.col("Forest area").first()
).with_columns(
    rel_diff=pl.col("area_diff") / pl.col("area_first")
).filter(pl.col("rel_diff").is_finite()).sort("rel_diff").drop_nulls().collect())

first_and_last_forest_area = forest_area.group_by("Entity").agg(
    area_first=pl.col("Forest area").first(),
    area_last=pl.col("Forest area").last(),
)
relative_change = first_and_last_forest_area.select(
    "Entity",
    rel_diff=(pl.col("area_last") - pl.col("area_first")) / pl.col("area_first")
).filter(pl.col("rel_diff").is_finite())
print(relative_change.sort("rel_diff").collect())

recent_weather = weather.filter(pl.col("time") > datetime(2014, 1, 1))
min_daily_temperatures = recent_weather.group_by_dynamic("time", every="1d").agg(min_temp=pl.col("temp").drop_nans().min())
top_nights = min_daily_temperatures.sort("min_temp", descending=True).head(10).collect()
print(top_nights)

print(weather.rolling("time", period="48h").agg(pl.col("prcp").sum()).top_k(10, by="prcp").collect())

million_cities = cities.filter(pl.col("population") > 1e6)
million_cities_with_country = million_cities.join(un, on="iso3", how="inner")
million_cities_per_region = (
    million_cities_with_country.group_by("region", "subregion")
    .len()
    .rename({"len": "count"})
    .sort("count", descending=True)
)
print(million_cities_per_region.collect())

million_cities = cities.filter(pl.col("population") > 1e6).sort("population", descending=True)
million_cities_with_country = million_cities.join(un, on="iso3", how="inner")
million_cities_per_region = (
    million_cities_with_country.group_by("region", "subregion")
    .agg(
        pl.col("population").count().alias("count"),
        pl.col("city").first(),
        pl.col("population").first(),
    )
    .sort("count", descending=True)
)
print(million_cities_per_region.collect())

forest_area_by_region = forest_area.join(un, left_on="Code", right_on="iso3", how="inner").collect().pivot(
    on="region", values="Forest area", index="Year", aggregate_function="sum"
)