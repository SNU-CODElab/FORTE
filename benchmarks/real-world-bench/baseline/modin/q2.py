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

path = "/root/KaggleDatasets/"

vlgr_df = pd.read_csv(path + "villagers_.csv")
popul_df = pd.read_csv(path + "acnh_villager_data_.csv")

print(popul_df.info())
print(vlgr_df.info())
print(vlgr_df.head())
print(popul_df.head())
print(vlgr_df.info())
print(popul_df.info())

print(vlgr_df["Name"].isin(popul_df['name']).sum())

mismatch_names = popul_df["name"][popul_df["name"].isin(vlgr_df["Name"]) == False]
print(mismatch_names)

popul_df['name'] = popul_df['name'].replace(['OHare'],"O\'Hare")
popul_df['name'] = popul_df['name'].replace(['Buck(Brows)'],"Buck")
popul_df['name'] = popul_df['name'].replace(['Renee'],"Renée")
popul_df['name'] = popul_df['name'].replace(['WartJr'],"Wart Jr.")
popul_df['name'] = popul_df['name'].replace(['Crackle(Spork)'],"Spork")

print(vlgr_df["Name"].isin(popul_df['name']).sum())

popul_df = popul_df.drop(popul_df[popul_df["name"].isin(vlgr_df["Name"]) == False].index)

popul_df.set_index('name', drop=True, inplace=True)
vlgr_df.set_index('Name', drop=True, inplace=True)
combined_df = popul_df.merge(vlgr_df, left_index=True, right_index=True)
combined_df.drop(columns=['Furniture List', 'Filename', 'Unique Entry ID', "Wallpaper", "Flooring", "Birthday", "Favorite Song"], inplace=True)
combined_df.sort_values(['tier', 'rank'], inplace=True)
combined_df['overall_ranking'] = np.arange(1, len(combined_df)+1)
combined_df.insert(2, 'overall_ranking', combined_df.pop('overall_ranking'))
overall_mean = combined_df.overall_ranking.mean(numeric_only=True)
print(f'The overall_mean is {overall_mean}, this would serve as a baseline for to compare against popularity performance of our features.')

print(combined_df.columns)
print(combined_df['Gender'].value_counts())
print(combined_df.groupby('tier'))
print(pd.pivot_table(combined_df, index = 'tier', values = 'Catchphrase', columns="Gender", aggfunc='count'))

species_ranking = combined_df.groupby('Species').mean(numeric_only=True)['overall_ranking'].to_frame().reset_index().sort_values('overall_ranking')
print(species_ranking)

print(combined_df.Personality.value_counts())

personality_ranking = combined_df.groupby('Personality').mean(numeric_only=True)['overall_ranking'].to_frame().reset_index().sort_values('overall_ranking')
print(pd.pivot_table(combined_df, index = 'tier', values = 'Catchphrase', columns="Personality", aggfunc='count'))

style_ranking1 = combined_df.groupby('Style 1').mean(numeric_only=True)['overall_ranking'].to_frame().reset_index().sort_values('overall_ranking')
style_ranking2 = combined_df.groupby('Style 2').mean(numeric_only=True)['overall_ranking'].to_frame().reset_index().sort_values('overall_ranking')

style_ranking = style_ranking1.copy()
style_series = (style_ranking1['overall_ranking'] + style_ranking2['overall_ranking'])/2
style_ranking["overall_ranking"] = style_series
print(style_ranking)

print(pd.pivot_table(combined_df, index = 'tier', values = 'Catchphrase', columns="Style 1", aggfunc='count'))
print(pd.pivot_table(combined_df, index = 'tier', values = 'Catchphrase', columns="Style 2", aggfunc='count'))
