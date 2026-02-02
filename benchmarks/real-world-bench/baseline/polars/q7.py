import polars as pl

teams = pl.read_csv('/data/yoonhochoi/rw_data_analysis/lazy_polars/nb_cloned_repos/Plotnine-Contest/2024/analyzing_baseball_data_with_r/data/lahman/Teams.csv')

print(teams.tail())

my_teams = (
    teams
    .filter(pl.col('yearID')>2000)
    .select('teamID', 'yearID', 'lgID', 'G', 'W', 'L', 'R', 'RA')
    .with_columns(
        RD=pl.col('R') - pl.col('RA'),
        Wpct=pl.col('W') / (pl.col('W') + pl.col('L'))
    )
)

print(my_teams.tail())
y = my_teams.select('Wpct').to_numpy()
x = my_teams.select('RD').to_numpy()