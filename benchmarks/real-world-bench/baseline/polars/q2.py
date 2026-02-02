import polars as pl

df = pl.read_csv("/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/plotly_figure_friday/us_elections/1976-2020-president.csv", ignore_errors = True)

print(
    df.filter((pl.col("year") == 2016) & (pl.col("state_po") == "NY")). \
        select([pl.col(col) for col in ["year", "state", "state_po", "candidate", "candidatevotes", "party_simplified", "party_detailed"]]). \
        sort("candidate")
)

df = df.group_by(["year", "state", "state_po", "candidate"]).agg([
    pl.col("candidatevotes").sum().alias("candidatevotes"),
    pl.col("totalvotes").max().alias("totalvotes"),
    (pl.col("candidatevotes").sum() / pl.col("totalvotes").max()).alias("candidatevotes_prop"),
    pl.when(
        (pl.col("party_simplified") == "REPUBLICAN").sum() > 0
    ).then(pl.lit("REPUBLICAN")).when(
        (pl.col("party_simplified") == "DEMOCRAT").sum() > 0
    ).then(pl.lit("DEMOCRAT")).otherwise(pl.lit("OTHER")).alias("party_simplified")
])

group_var = ["year", "state", "state_po"]
state_group_var = ["state", "state_po"]

other_party_prop_df = df.filter(pl.col("party_simplified") == "OTHER"). \
    group_by(group_var). \
    agg(pl.col("candidatevotes_prop").sum().alias("candidatevotes_prop")).\
    sort(group_var)

rep_party_prop_df = df.join(other = df.filter(pl.col("party_simplified") != "OTHER").group_by(group_var).agg(pl.col("candidatevotes").sum().alias("totalvotes_no_other")), on = group_var). \
    filter(pl.col("party_simplified") == "REPUBLICAN"). \
    with_columns((pl.col("candidatevotes") / pl.col("totalvotes_no_other")).alias("candidatevotes_prop_no_other")). \
    sort(group_var)

rep_party_prop_diff_df = rep_party_prop_df.group_by(state_group_var). \
    agg(pl.col("candidatevotes_prop").min().alias("prop_min")). \
    join(rep_party_prop_df.group_by(state_group_var).agg(pl.col("candidatevotes_prop").max().alias("prop_max")), on = state_group_var). \
    with_columns((pl.col("prop_max") - pl.col("prop_min")).alias("candidatevotes_prop_diff")). \
    sort("candidatevotes_prop_diff", descending = True)

top_diff_states = list(rep_party_prop_diff_df.top_k(10, by = "candidatevotes_prop_diff")["state_po"])

third_party_df = df.filter((pl.col("party_simplified") == "OTHER") & (pl.col("candidatevotes_prop") >= 0.03) & ~(pl.col("candidate").is_in(["", "OTHER", "NONE OF THE ABOVE", "BLANK VOTE", "NOT DESIGNATED"])))