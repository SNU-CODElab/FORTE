import time

__ray_init_time__0 = time.perf_counter()

import ray
ray.init(
    _temp_dir="/tmp/modin_ray_tmp",
    num_cpus=16,
    _system_config={"local_fs_capacity_threshold": 0.99},
)

__ray_init_time__1 = time.perf_counter()
print(f"__RAY_INIT_TIME__:{__ray_init_time__1 - __ray_init_time__0}")

import modin.pandas as pd
import numpy as np

root_path = "/root/KaggleDatasets/"

train = pd.read_csv(root_path + 'games_train.csv')
test = pd.read_csv(root_path + 'games_test.csv')

country_codes = pd.read_csv(root_path + 'country_codes.csv')
country_continents = pd.read_csv(root_path + 'country_continents.csv')
gdp_per_capita = pd.read_csv(root_path + 'country_gdp_per_capita.csv')
gdp_ppp = pd.read_csv(root_path + 'country_gdp_ppp.csv')
gdp = pd.read_csv(root_path + 'country_gdp.csv')
indicators = pd.read_csv(root_path + 'country_indicators_2023.csv')
population = pd.read_csv(root_path + 'country_population.csv')

print(train.info())
print(test.info())
print(country_codes.info())
print(country_continents.info())
print(gdp_per_capita.info())
print(gdp_ppp.info())
print(gdp.info())
print(indicators.info())
print(population.info())

merged_data = train.merge(country_continents, on='noc', how='left', suffixes=('', '_continents'))
merged_data = merged_data.merge(
    population, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_pop"))
merged_data = merged_data.merge(
    indicators, left_on='alpha-2', right_on='Abbreviation', how='left', suffixes=("", "_ind"))
merged_data = merged_data.merge(
    gdp, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_gdp"))
merged_data = merged_data.merge(
    gdp_ppp, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_gdp_ppp"))
merged_data = merged_data.merge(
    gdp_per_capita, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_gdp_ppp_cap"))
print("합쳐진 데이터의 크기:", merged_data.shape)
print("합쳐진 데이터의 컬럼들:", list(merged_data.columns))

merged_data = merged_data.loc[:, ~merged_data.columns.duplicated()]
print("중복 제거 후 데이터의 크기:", merged_data.shape)

train_preped = merged_data.iloc[:, 2:]
train_preped = train_preped.dropna(axis=1, how='all')
print("최종 훈련 데이터의 크기:", train_preped.shape)
print("최종 훈련 데이터의 컬럼들:", list(train_preped.columns))

print(train_preped.head())

categorical_columns = train_preped.select_dtypes(include=['object']).columns
for col in categorical_columns:
    train_preped[col] = pd.Categorical(train_preped[col]).codes

numeric_columns = train_preped.select_dtypes(include=[np.number]).columns
for col in numeric_columns:
    train_preped[col] = train_preped[col].fillna(train_preped[col].mean())

print(train_preped.isnull().sum(axis=1).sum())

X = train_preped.copy().drop(['point'], axis=1)
y = train_preped['point']

print("특성:", X.columns)
print("타겟:", y.name)

test_preped = test.merge(country_continents, on='noc', how='left', suffixes=('', '_continents'))
test_preped = test_preped.merge(
    population, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_pop"))
test_preped = test_preped.merge(
    indicators, left_on='alpha-2', right_on='Abbreviation', how='left', suffixes=("", "_ind"))
test_preped = test_preped.merge(
    gdp, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_gdp"))
test_preped = test_preped.merge(
    gdp_ppp, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_gdp_ppp"))
test_preped = test_preped.merge(
    gdp_per_capita, left_on='alpha-3', right_on='Code', how='left', suffixes=("", "_gdp_ppp_cap"))
test_preped = test_preped[X.columns]

categorical_columns = test_preped.select_dtypes(include=['object']).columns
for col in categorical_columns:
    test_preped[col] = pd.Categorical(test_preped[col]).codes

numeric_columns = test_preped.select_dtypes(include=[np.number]).columns
for col in numeric_columns:
    test_preped[col] = test_preped[col].fillna(test_preped[col].mean())
