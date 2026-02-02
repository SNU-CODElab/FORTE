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

passmark = 40

df = pd.read_csv("/root/KaggleDatasets/StudentsPerformance_.csv")

print(df.info())

print(df.head())
print(df.shape)
print(df.describe())
print(df.isnull().sum())

df['Math_PassStatus'] = np.where(df['math score']<passmark, 'F', 'P')
print(df.Math_PassStatus.value_counts())

df['Reading_PassStatus'] = np.where(df['reading score']<passmark, 'F', 'P')
print(df.Reading_PassStatus.value_counts())

df['Writing_PassStatus'] = np.where(df['writing score']<passmark, 'F', 'P')
print(df.Writing_PassStatus.value_counts())

df['OverAll_PassStatus'] = df.apply(lambda x : 'F' if x['Math_PassStatus'] == 'F' or 
                                    x['Reading_PassStatus'] == 'F' or x['Writing_PassStatus'] == 'F' else 'P', axis =1)
print(df.OverAll_PassStatus.value_counts())

df['Total_Marks'] = df['math score']+df['reading score']+df['writing score']
df['Percentage'] = df['Total_Marks']/3

def GetGrade(Percentage, OverAll_PassStatus):
    if ( OverAll_PassStatus == 'F'):
        return 'F'    
    if ( Percentage >= 80 ):
        return 'A'
    if ( Percentage >= 70):
        return 'B'
    if ( Percentage >= 60):
        return 'C'
    if ( Percentage >= 50):
        return 'D'
    if ( Percentage >= 40):
        return 'E'
    else: 
        return 'F'

df['Grade'] = df.apply(lambda x : GetGrade(x['Percentage'], x['OverAll_PassStatus']), axis=1)
print(df.Grade.value_counts())
