import os
import time
import argparse

import polars as pl
from forte.optimizer.card_model import PGEstimator

DEFAULT_SCALES = ["S1", "S10", "S20"]
DEFAULT_TPCH_ROOT = "/root/data/yoonhochoi/tpch"

TPC_H_TABLES = [
    "customer",
    "lineitem",
    "nation",
    "orders",
    "part",
    "partsupp",
    "region",
    "supplier",
]

REALWORLD_DATASETS = [
    "./datasets/KaggleDatasets/course_data_clean_.csv",
    "./datasets/KaggleDatasets/villagers_.csv",
    "./datasets/KaggleDatasets/acnh_villager_data_.csv",
    "./datasets/KaggleDatasets/Startup_Counts_Across_India_.csv",
    "./datasets/KaggleDatasets/feedback3/train_.csv",
    "./datasets/KaggleDatasets/feedback3/test_.csv",
    "./datasets/KaggleDatasets/kaggle_survey_2022_responses__.csv",
    "./datasets/KaggleDatasets/adidas_.csv",
    "./datasets/KaggleDatasets/movie_combined.csv",
    "./datasets/KaggleDatasets/SampleSuperstore_.csv",
    "./datasets/KaggleDatasets/StudentsPerformance_.csv",
    "./datasets/KaggleDatasets/netflix_titles_.csv",
    "./datasets/KaggleDatasets/games_train.csv",
    "./datasets/KaggleDatasets/games_test.csv",
    "./datasets/KaggleDatasets/country_codes.csv",
    "./datasets/KaggleDatasets/country_continents.csv",
    "./datasets/KaggleDatasets/country_gdp_per_capita.csv",
    "./datasets/KaggleDatasets/country_gdp_ppp.csv",
    "./datasets/KaggleDatasets/country_gdp.csv",
    "./datasets/KaggleDatasets/_country_indicators_2023.csv",
    "./datasets/KaggleDatasets/country_population.csv",
    "./datasets/KaggleDatasets/MNCAATourneySlots.csv",
    "./datasets/KaggleDatasets/2024_tourney_seeds.csv",
    "./datasets/KaggleDatasets/submission.csv",
    "./datasets/KaggleDatasets/train.csv",
    "./datasets/KaggleDatasets/test.csv",
    "./datasets/KaggleDatasets/train-metadata.csv",
    "./datasets/KaggleDatasets/hms_train.csv",
    "./datasets/KaggleDatasets/hms_test.csv",

    "./datasets/GitHubDatasets/Data-Pipeline/data/recipes-2_2gb.csv",
    "./datasets/GitHubDatasets/Data-Pipeline/data/ingredient-recipe-2.csv",
    "./datasets/GitHubDatasets/Data-Pipeline/data/ingredients-2.csv",
    "./datasets/GitHubDatasets/fusion/datasets/mlp_2gb.csv",
    "./datasets/GitHubDatasets/Plotnine-Contest/2024/analyzing_baseball_data_with_r/data/lahman/Teams.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ssl_grad_var/acc0_2gb.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ssl_grad_var/acc8_2gb.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ssl_grad_var/acc16_2gb.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ssl_grad_var/acc32_2gb.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ssl_grad_var/acc4_2gb.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ssl_grad_var/acc1_2gb.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ssl_grad_var/acc2_2gb.csv",
    "./datasets/GitHubDatasets/w2v2-batch-size/plot/ft_asr_against_steps/merged_augmented.csv",
    "./datasets/GitHubDatasets/h-arc/data/data.csv",
    "./datasets/GitHubDatasets/h-arc/data/summary_data.csv",
    "./datasets/GitHubDatasets/h-arc/data_/ARC_evaluation_tasks.csv",
    "./datasets/GitHubDatasets/h-arc/data_/ARC_training_tasks.csv",
    "./datasets/GitHubDatasets/nyc-properties-knowledge-graph/data/deed.csv",
    "./datasets/GitHubDatasets/nyc-properties-knowledge-graph/data/tax.csv",
    "./datasets/GitHubDatasets/nyc-properties-knowledge-graph/data/permit.csv",
    "./datasets/GitHubDatasets/eda-polars-way/data/our_world_in_data/forest-area-km.csv",
    "./datasets/GitHubDatasets/eda-polars-way/data/our_world_in_data/electricity-source.csv",
    "./datasets/GitHubDatasets/eda-polars-way/data/un_basic.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/chameleon/3-1000genomes-5percent.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/chameleon/3-1000genomes-1percent.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/alderaan/2-memory-management/workflow-memory-2024-03-09-17-39-07/results.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/alderaan/2-memory-management/workflow-memory-2024-03-09-17-39-07/results-memory.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/alderaan/2-memory-management/workflow-memory-2024-03-09-17-37-16/results.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/alderaan/2-memory-management/workflow-memory-2024-03-09-17-37-16/results-memory.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/alderaan/2-memory-management/workflow-memory-2024-03-09-17-40-58/results.csv",
    "./datasets/GitHubDatasets/sc24-proxystore-analysis/data/alderaan/2-memory-management/workflow-memory-2024-03-09-17-40-58/results-memory.csv",
    "./datasets/GitHubDatasets/plotly_figure_friday/us_elections/1976-2020-president.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-02-13_2023-02-20.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-05-30_2022-06-06.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-07-31_2023-08-07.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-03-11_2024-03-18.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-04-29_2024-05-06.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-07-04_2022-07-11.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-09-25_2023-10-02.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-10-23_2023-10-30.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-01-08_2024-01-15.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-12-12_2022-12-19.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-09-18_2023-09-25.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-10-14_2024-10-21.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-10-17_2022-10-24.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-06-26_2023-07-03.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-11-20_2023-11-27.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-08-29_2022-09-05.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-09-12_2022-09-19.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2025-01-13_2025-01-20.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-11-07_2022-11-14.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-05-09_2022-05-16.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-06-10_2024-06-17.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-10-24_2022-10-31.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-07-18_2022-07-25.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-04-03_2023-04-10.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-06-24_2024-07-01.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-12-16_2024-12-23.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-07-25_2022-08-01.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-08-07_2023-08-14.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-04-17_2023-04-24.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-10-28_2024-11-04.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-03-25_2024-04-01.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-06-05_2023-06-12.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-07-10_2023-07-17.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-08-28_2023-09-04.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-10-02_2023-10-09.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-01-16_2023-01-23.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-05-08_2023-05-15.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-11-27_2023-12-04.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-10-07_2024-10-14.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-07-24_2023-07-31.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-03-06_2023-03-13.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-05-06_2024-05-13.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-07-22_2024-07-29.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-08-19_2024-08-26.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-02-19_2024-02-26.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-05-13_2024-05-20.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-11-21_2022-11-28.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-01-22_2024-01-29.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-06-06_2022-06-13.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-07-03_2023-07-10.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-09-19_2022-09-26.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-10-30_2023-11-06.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-10-09_2023-10-16.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-12-02_2024-12-09.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-02-06_2023-02-13.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-05-16_2022-05-23.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-08-05_2024-08-12.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-06-12_2023-06-19.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-12-18_2023-12-25.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-02-20_2023-02-27.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-05-27_2024-06-03.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-07-01_2024-07-08.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-06-03_2024-06-10.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-01-23_2023-01-30.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-12-09_2024-12-16.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-01-29_2024-02-05.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-08-15_2022-08-22.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-11-06_2023-11-13.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-06-13_2022-06-20.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-11-14_2022-11-21.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-11-18_2024-11-25.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-10-03_2022-10-10.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-06-17_2024-06-24.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-01-30_2023-02-06.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-01-02_2023-01-09.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-01-15_2024-01-22.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-05-22_2023-05-29.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-08-21_2023-08-28.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2025-01-06_2025-01-13.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-12-11_2023-12-18.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-03-20_2023-03-27.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-12-26_2023-01-02.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-04-08_2024-04-15.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-05-01_2023-05-08.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-09-05_2022-09-12.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-04-10_2023-04-17.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-10-21_2024-10-28.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-08-01_2022-08-08.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-06-19_2023-06-26.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-10-16_2023-10-23.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-09-26_2022-10-03.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-08-26_2024-09-02.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-05-29_2023-06-05.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-10-31_2022-11-07.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-12-30_2025-01-06.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-07-15_2024-07-22.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-07-17_2023-07-24.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-03-13_2023-03-20.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-09-02_2024-09-09.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-09-30_2024-10-07.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-09-11_2023-09-18.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-07-11_2022-07-18.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-03-04_2024-03-11.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-09-23_2024-09-30.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-04-15_2024-04-22.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-12-23_2024-12-30.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-04-24_2023-05-01.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-09-09_2024-09-16.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-09-04_2023-09-11.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-04-01_2024-04-08.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-10-10_2022-10-17.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-11-25_2024-12-02.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-05-23_2022-05-30.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-01-01_2024-01-08.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-12-05_2022-12-12.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-11-04_2024-11-11.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-02-12_2024-02-19.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-03-18_2024-03-25.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-12-25_2024-01-01.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-02-27_2023-03-06.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-02-05_2024-02-12.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-08-12_2024-08-19.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-04-25_2022-05-02.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-06-20_2022-06-27.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-05-02_2022-05-09.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-07-08_2024-07-15.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-12-04_2023-12-11.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-06-27_2022-07-04.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-11-13_2023-11-20.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-07-29_2024-08-05.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-12-19_2022-12-26.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-11-11_2024-11-18.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-09-16_2024-09-23.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-04-22_2024-04-29.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-02-26_2024-03-04.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-08-14_2023-08-21.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-11-28_2022-12-05.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-01-09_2023-01-16.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-08-08_2022-08-15.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-05-15_2023-05-22.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2022-08-22_2022-08-29.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2024-05-20_2024-05-27.csv",
    "./datasets/GitHubDatasets/cycle-station-predictions/weekly-london-cycles-db/data/2023-03-27_2023-04-03.csv",
    "./datasets/GitHubDatasets/bioinformatics/datasets/ToothGrowth.csv",
    "./datasets/GitHubDatasets/ehr-fm-interop/mimic-iv-demo/2.2/hosp/d_icd_diagnoses.csv",
    "./datasets/GitHubDatasets/ehr-fm-interop/mimic-iv-demo/2.2/hosp/admissions.csv",
    "./datasets/GitHubDatasets/ehr-fm-interop/mimic-iv-demo/2.2/hosp/diagnoses_icd.csv",
]

def build_estimator_for_df(
    df: pl.DataFrame,
    stats_path: str,
    mcv_k: int,
    buckets: int,
    multi_mcv_k: int,
    n_jobs: int | None,
    collect_multi_mcv,
    verbose: bool,
):
    est = PGEstimator(
        df,
        mcv_k=mcv_k,
        buckets=buckets,
        multi_mcv_k=multi_mcv_k,
        n_jobs=n_jobs,
        collect_multi_mcv=collect_multi_mcv,
        verbose=verbose,
    )
    est.save(stats_path)

def build_estimator_for_tpch_table(
    csv_path: str,
    mcv_k: int,
    buckets: int,
    multi_mcv_k: int,
    n_jobs: int | None,
    collect_multi_mcv,
    verbose: bool,
):
    table_name = os.path.splitext(os.path.basename(csv_path))[0]
    stats_path = os.path.join(os.path.dirname(csv_path), f"{table_name}_stats.json")

    print(f"\n=== [TPC-H] Building estimator for table: {table_name} ===")
    print(f"  CSV:   {csv_path}")
    print(f"  Stats: {stats_path}")

    if not os.path.exists(csv_path):
        print(f"  [WARN] Missing: {csv_path}")
        return

    start = time.time()
    df = pl.read_csv(csv_path)
    build_estimator_for_df(
        df=df,
        stats_path=stats_path,
        mcv_k=mcv_k,
        buckets=buckets,
        multi_mcv_k=multi_mcv_k,
        n_jobs=n_jobs,
        collect_multi_mcv=collect_multi_mcv,
        verbose=verbose,
    )
    print(f"  -> Done in {time.time() - start:.2f} sec")


def build_tpch_estimators_for_scale(
    scale: str,
    root_dir: str,
    mcv_k: int,
    buckets: int,
    multi_mcv_k: int,
    n_jobs: int | None,
    collect_multi_mcv,
    verbose: bool,
):
    scale_dir = os.path.join(root_dir, scale, "csvs")
    print(f"\n##### [TPC-H] Processing scale {scale} #####")

    for table in TPC_H_TABLES:
        csv_path = os.path.join(scale_dir, f"{table}.csv")
        build_estimator_for_tpch_table(
            csv_path=csv_path,
            mcv_k=mcv_k,
            buckets=buckets,
            multi_mcv_k=multi_mcv_k,
            n_jobs=n_jobs,
            collect_multi_mcv=collect_multi_mcv,
            verbose=verbose,
        )

def build_estimator_for_realworld_file(
    csv_path: str,
    mcv_k: int,
    buckets: int,
    multi_mcv_k: int,
    n_jobs: int | None,
    collect_multi_mcv,
    verbose: bool,
):
    base = os.path.basename(csv_path)
    dataset_name = os.path.splitext(base)[0]
    out_dir = os.path.dirname(csv_path)
    stats_path = os.path.join(out_dir, f"{dataset_name}_stats.json")

    print(f"\n=== [REAL] Building estimator for dataset: {dataset_name} ===")
    print(f"  CSV:   {csv_path}")
    print(f"  Stats: {stats_path}")

    if not os.path.exists(csv_path):
        print(f"  [WARN] File does not exist, skipping: {csv_path}")
        return

    start = time.time()
    df = pl.read_csv(csv_path, infer_schema_length=100000)
    build_estimator_for_df(
        df=df,
        stats_path=stats_path,
        mcv_k=mcv_k,
        buckets=buckets,
        multi_mcv_k=multi_mcv_k,
        n_jobs=n_jobs,
        collect_multi_mcv=collect_multi_mcv,
        verbose=verbose,
    )
    print(f"  -> Done in {time.time() - start:.2f} sec")

def main():
    parser = argparse.ArgumentParser(
        description="Build PGEstimator stats for TPC-H tables and real-world datasets, saving per-table/dataset JSON."
    )

    parser.add_argument(
        "--tpch-root",
        type=str,
        default=DEFAULT_TPCH_ROOT,
        help=f"Root directory containing tpch/<scale>/csvs (default: {DEFAULT_TPCH_ROOT})",
    )
    parser.add_argument(
        "--tpch-scales",
        type=str,
        nargs="+",
        default=DEFAULT_SCALES,
        help=f"List of TPC-H scales to process (default: {' '.join(DEFAULT_SCALES)})",
    )

    parser.add_argument(
        "--mcv-k",
        type=int,
        default=10,
        help="Number of most common values to track per column (default: 10)",
    )
    parser.add_argument(
        "--buckets",
        type=int,
        default=100,
        help="Number of histogram buckets (default: 100)",
    )
    parser.add_argument(
        "--multi-mcv-k",
        type=int,
        default=10,
        help="Number of multi-column MCV entries (default: 10)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=16,
        help="Max parallel workers; default: 16",
    )
    parser.add_argument(
        "--collect-multi-mcv",
        type=str,
        default="pairs",
        choices=["pairs", "all", "none"],
        help="What multi-MCV stats to collect: 'pairs', 'all', or 'none' (default: pairs)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose output from PGEstimator / PGColumnStats",
    )

    parser.add_argument(
        "--skip-tpch",
        action="store_true",
        help="Skip building TPC-H estimators.",
    )
    parser.add_argument(
        "--skip-real",
        action="store_true",
        help="Skip building real-world dataset estimators.",
    )

    args = parser.parse_args()

    if args.collect_multi_mcv == "none":
        collect_multi_mcv = False
    else:
        collect_multi_mcv = args.collect_multi_mcv

    print("== Global estimator config ==")
    print("MCV_k:", args.mcv_k)
    print("Buckets:", args.buckets)
    print("Multi MCV_k:", args.multi_mcv_k)
    print("Collect multi-MCV:", collect_multi_mcv)
    print("n_jobs:", args.n_jobs)
    print("Verbose:", args.verbose)

    if not args.skip_tpch:
        print("\n================ TPC-H =================")
        print("TPC-H root:", args.tpch_root)
        print("TPC-H scales:", args.tpch_scales)

        for scale in args.tpch_scales:
            if scale == "S20":
                nj = 8
            else:
                nj = args.n_jobs

            build_tpch_estimators_for_scale(
                scale=scale,
                root_dir=args.tpch_root,
                mcv_k=args.mcv_k,
                buckets=args.buckets,
                multi_mcv_k=args.multi_mcv_k,
                n_jobs=nj,
                collect_multi_mcv=collect_multi_mcv,
                verbose=args.verbose,
            )
    else:
        print("\n[INFO] Skipping TPC-H estimators (--skip-tpch).")

    if not args.skip_real:
        print("\n================ REAL-WORLD =================")
        for csv_path in REALWORLD_DATASETS:
            build_estimator_for_realworld_file(
                csv_path=csv_path,
                mcv_k=args.mcv_k,
                buckets=args.buckets,
                multi_mcv_k=args.multi_mcv_k,
                n_jobs=args.n_jobs,
                collect_multi_mcv=collect_multi_mcv,
                verbose=args.verbose,
            )
    else:
        print("\n[INFO] Skipping real-world estimators (--skip-real).")


if __name__ == "__main__":
    main()
