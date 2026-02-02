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
path = "/root/KaggleDatasets/"

df = pd.read_csv(path + 'kaggle_survey_2022_responses__.csv')
print(df)

df = df[1:]
print(df.info())

df['Duration (in seconds)'] = df['Duration (in seconds)'].astype('int',errors="ignore")
df.loc[df["Q3"] == "Nonbinary", "Q3"] = "Others"
df.loc[df["Q3"] == "Prefer not to say", "Q3"] = "Others"
df.loc[df["Q3"] == "Prefer to self-describe", "Q3"] = "Others"
gender_count = df.groupby(['Q3']).size().reset_index().rename(columns={0: 'count'})
duration_count = df.groupby(['Duration (in seconds)']).size().reset_index().rename(columns={0: 'count'})
duration_count = duration_count[:1000]
age_count = df.groupby(['Q2']).size().reset_index().rename(columns={0: 'count'})
country_count = df.groupby(['Q4']).size().reset_index().rename(columns={0: 'count'})
country_count = country_count.sort_values(by=['count'], ascending=False).reset_index(drop=True)
country_count = country_count[:10]
country_df = df.groupby(['Q4']).size().reset_index().rename(columns={0: 'count'})
student_count = df.groupby(['Q5']).size().reset_index().rename(columns={0: 'count'})
degree_count = df.groupby(['Q8']).size().reset_index().rename(columns={0: 'count'})
degree_count.loc[degree_count["Q8"] == "Some college/university study without earning a bachelor’s degree", "Q8"] = "College Without Bachelors"
experience_count = df.groupby(['Q16']).size().reset_index().rename(columns={0: 'count'})
annual_income_df = df.groupby(['Q29']).size().reset_index().rename(columns={0: 'count'})
gender_duration_count = df.groupby(['Duration (in seconds)', 'Q3']).size().reset_index().rename(columns={0: 'count'})
gender_duration_count = gender_duration_count[:3000]
country_gender = df.groupby(['Q4', 'Q3']).size().reset_index().rename(columns={0: 'count'})
age_duration_df = df[df['Duration (in seconds)']<2000].groupby('Q2')['Duration (in seconds)'].mean().round(1).reset_index()
education_gender = df.groupby(['Q8', 'Q3']).size().reset_index().rename(columns={0: 'count'})
top_9_countries = ['United States of America','Other', 'Brazil',
                   'Nigeria', 'Pakistan', 'Japan', 'China', 'Egypt', 'Mexico']
top_9_countries_df = df[df['Q4'].isin(top_9_countries)]
gender_student = df.groupby(['Q3', 'Q5']).size().reset_index().rename(columns={0: 'count'})
