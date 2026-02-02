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
root_path = "/root/KaggleDatasets/"
train=pd.read_csv(root_path + 'train.csv')
test=pd.read_csv(root_path + 'test.csv')

print(train.head())
print("Train shape:",train.shape)
print("Test shape:",test.shape)

numeric_cols = [col for col in train.columns if train[col].dtype in ['float64', 'int64']]
train_numeric = train[numeric_cols]
print(train_numeric.describe())

import numpy as np

target = 'bg+1:00'
for column in train.columns:
    data_type = str(train[column].dtype)
    non_null_count_train= np.round(100-train[column].count()/train.shape[0]*100,1)
    if column!=target:
        non_null_count_test = np.round(100-test[column].count()/test.shape[0]*100,1)
    else:
        non_null_count_test="NA"

train['time'] = pd.to_datetime(train['time'], format='%H:%M:%S')
test['time'] = pd.to_datetime(test['time'], format='%H:%M:%S')

train['hour'] = train['time'].dt.hour
train['minute'] = train['time'].dt.minute
test['hour'] = test['time'].dt.hour
test['minute'] = test['time'].dt.minute

train.drop('time', axis=1, inplace=True)
test.drop('time', axis=1, inplace=True)

test_features = test.columns.tolist()
