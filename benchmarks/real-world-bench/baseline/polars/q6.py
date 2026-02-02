import polars as pl
import os

MIMIC_DIR = "/data/yoonhochoi/rw_data_analysis/lazy_polars/nb_cloned_repos/ehr-fm-interop/mimic-iv-demo/2.2/"

diagnosis_df = pl.read_csv(os.path.join(MIMIC_DIR, "hosp/diagnoses_icd.csv"))
admissions_df = pl.read_csv(os.path.join(MIMIC_DIR, "hosp/admissions.csv"))

admissions_df = admissions_df.with_columns([
    pl.col('admittime').str.strptime(pl.Datetime, '%Y-%m-%d %H:%M:%S').alias('admit_time'),
    pl.col('dischtime').str.strptime(pl.Datetime, '%Y-%m-%d %H:%M:%S').alias('discharge_time')
])
admissions_df = admissions_df.sort(by=['subject_id', 'admit_time'])
admissions_df = admissions_df.with_columns([
    pl.col('discharge_time').shift(1).over('subject_id').alias('prev_discharge_time')
])

admissions_df = admissions_df.select(["subject_id", "hadm_id", "admit_time", "discharge_time", "prev_discharge_time"])
merged_df = diagnosis_df.join(admissions_df, on=['subject_id', 'hadm_id'])
merged_df = merged_df.sort(by=['subject_id', 'admit_time'])
merged_df = merged_df.with_columns([
    pl.col('icd_code').cum_count().over(['subject_id', 'icd_code']).alias('icd_count')
])
print(merged_df)

unique_diagnoses_df = merged_df.filter(pl.col('icd_count') == 1)
unique_diagnoses_df = unique_diagnoses_df.drop(['icd_count'])

print(unique_diagnoses_df)

timeframe_days = 365

filtered_diagnoses_df = unique_diagnoses_df.with_columns([
    pl.when(pl.col('prev_discharge_time').is_not_null())
    .then(pl.col('admit_time') - pl.col('prev_discharge_time'))
    .otherwise(pl.duration(days=0))
    .alias('time_diff')
]).filter(pl.col('prev_discharge_time').is_not_null() & (pl.col('time_diff').dt.total_days() <= timeframe_days))

print(filtered_diagnoses_df)

icd_code_counts = filtered_diagnoses_df.group_by(['icd_version', 'icd_code']).agg([
    pl.count('icd_code').alias('count')
])

sorted_counts = icd_code_counts.sort("count", descending=True)

icd_def_df = pl.read_csv(os.path.join(MIMIC_DIR, 'hosp/d_icd_diagnoses.csv'), schema_overrides={'icd_code': pl.Utf8})
counts_with_description = sorted_counts.join(icd_def_df, on=['icd_code', 'icd_version'], how='left')

top_diagnoses = counts_with_description.select(["icd_version", "icd_code", "long_title", "count"])[0:20]
