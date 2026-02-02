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

course = pd.read_csv(path + "course_data_clean_.csv")

print(course.info())

print(course.shape)

print(course.head(10))

print(course.tail(10))

print(course.describe())

print(course.info())

course = course.dropna()
course[["course_unit", "course_num"]] = course["course_code"].str.split(" ", expand=True)
print(course)

print(course[course["num_reviews"] < 10].index)

course.drop(course[course["num_reviews"] < 10].index, inplace=True)
print(course)

for i in ["useful", "easy", "liked"]:
    course[i] = course[i].str.replace("%", "")
    course[i] = course[i].astype("int")
course.set_index("course_unit", inplace=True)
print(course)

course.drop(["course_title", "reviews", "course_rating"], axis=1, inplace=True)
print(course)

print(course.info())

course_gp = course.groupby("course_unit").mean(numeric_only=True)
print(course_gp)

course["course_rating_mean"] = None
for i in course_gp.index:
    course.loc[i, "course_rating_mean"] = course_gp.loc[i, "course_rating_int"]
print(course)

course.reset_index(inplace=True)
print(course)

print(course.groupby("course_unit").mean(numeric_only=True)["course_rating_int"])
print(course[course["course_code"].str.startswith("CS")].value_counts())
print(course)

course.sort_values("course_rating_mean", ascending=False, inplace=True)
course.reset_index(inplace=True)
course.set_index("course_unit", inplace=True)
print(course.loc["KOREA", "course_rating_mean"].value_counts())


KOREA = course.loc["KOREA", :]
print(course.loc["CHINA", "course_rating_mean"].value_counts())

china = course.loc["CHINA", :]
print(course.loc["CHINA", "course_rating_mean"].value_counts())

span = course.loc["SPAN", :]
print(course.loc["CS", "course_rating_mean"].value_counts())

cs = course.loc["CS", :]
print(cs)

cs_mean = cs.groupby("course_code").mean(numeric_only=True).sort_values("course_rating_int", ascending=False)
print(cs_mean)

print(course.loc["WKRPT", "course_rating_mean"].value_counts())

wkrpt = course.loc["WKRPT", :]
print(wkrpt)

wkrpt_mean = wkrpt.groupby("course_code").mean(numeric_only=True).sort_values("course_rating_int", ascending=False)
print(wkrpt_mean)

print(course.loc["PD", "course_rating_mean"].value_counts())

_pd = course.loc["PD", :]
print(_pd)

pd_mean = _pd.groupby("course_code").mean(numeric_only=True).sort_values("course_rating_int", ascending=False)
print(pd_mean)
