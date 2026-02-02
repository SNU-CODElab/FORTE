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
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv('/root/KaggleDatasets/netflix_titles_.csv')
print(df.head(3))

for i in df.columns:
    null_rate = df[i].isna().sum() / len(df) * 100 
    if null_rate > 0 :
        print("{} null rate: {}%".format(i,round(null_rate,2)))

df['country'] = df['country'].fillna(df['country'].mode()[0])
df['cast'].replace(np.nan, 'No Data',inplace  = True)
df['director'].replace(np.nan, 'No Data',inplace  = True)
df.dropna(inplace=True)
print(df.isnull().sum())
print(df.info())

df["date_added"] = pd.to_datetime(df['date_added'].str.strip(), format='%B %d, %Y')

df['month_added']=df['date_added'].dt.month
df['month_name_added']=df['date_added'].dt.month_name()
df['year_added'] = df['date_added'].dt.year
print(df.head(3))

x=df.groupby(['type'])['type'].count()
y=len(df)
r=((x/y)).round(2)
mf_ratio = pd.DataFrame(r).T

for i in mf_ratio.index:
    _ = int(mf_ratio['Movie'][i]*100)
    _ = mf_ratio['Movie'][i]/2
    _ = mf_ratio['Movie'][i]/2
    
for i in mf_ratio.index:
    _ = int(mf_ratio['TV Show'][i]*100)
    _ = mf_ratio['Movie'][i]+mf_ratio['TV Show'][i]/2
    _ = mf_ratio['Movie'][i]+mf_ratio['TV Show'][i]/2

df['count'] = 1

df['first_country'] = df['country'].apply(lambda x: x.split(",")[0])
print(df['first_country'].head())

ratings_ages = {
    'TV-PG': 'Older Kids',
    'TV-MA': 'Adults',
    'TV-Y7-FV': 'Older Kids',
    'TV-Y7': 'Older Kids',
    'TV-14': 'Teens',
    'R': 'Adults',
    'TV-Y': 'Kids',
    'NR': 'Adults',
    'PG-13': 'Teens',
    'TV-G': 'Kids',
    'PG': 'Older Kids',
    'G': 'Kids',
    'UR': 'Adults',
    'NC-17': 'Adults'
}

df['target_ages'] = df['rating'].replace(ratings_ages)
print(df['target_ages'].unique())

df['genre'] = df['listed_in'].apply(lambda x :  x.replace(' ,',',').replace(', ',',').split(',')) 
df['first_country'].replace('United States', 'USA', inplace=True)
df['first_country'].replace('United Kingdom', 'UK',inplace=True)
df['first_country'].replace('South Korea', 'S. Korea',inplace=True)

data = df.groupby('first_country')['count'].sum().sort_values(ascending=False)[:10]
country_order = df['first_country'].value_counts()[:11].index

df = df._to_pandas()

data_q2q3 = df[['type', 'first_country']].groupby('first_country')['type'].value_counts().unstack().loc[country_order]

df = pd.DataFrame(df)
data_q2q3 = pd.DataFrame(data_q2q3)

data_q2q3['sum'] = data_q2q3.sum(axis=1)
data_q2q3_ratio = (data_q2q3.T / data_q2q3['sum']).loc[['Movie', 'TV Show'],:].T.sort_values(by='Movie',ascending=False)[::-1]

order = pd.DataFrame(df.groupby('rating')['count'].sum().sort_values(ascending=False).reset_index())
rating_order = list(order['rating'])

df = df._to_pandas()

mf = df.groupby('type')['rating'].value_counts().unstack().sort_index().fillna(0).astype(int)[rating_order]

df = pd.DataFrame(df)
mf = pd.DataFrame(mf)

movie = mf.loc['Movie']
tv = - mf.loc['TV Show']
df = df._to_pandas()

data_sub = df.groupby('type')['year_added'].value_counts().unstack().fillna(0).loc[['TV Show','Movie']].cumsum(axis=0).T
df = pd.DataFrame(df)
data_sub = pd.DataFrame(data_sub)

month_order = ['January',
 'February',
 'March',
 'April',
 'May',
 'June',
 'July',
 'August',
 'September',
 'October',
 'November',
 'December']

df['month_name_added'] = pd.Categorical(df['month_name_added'], categories=month_order, ordered=True)

df = df._to_pandas()

data_sub = df.groupby('type')['month_name_added'].value_counts().unstack().fillna(0).loc[['TV Show','Movie']].cumsum(axis=0).T
df = pd.DataFrame(df)
data_sub = pd.DataFrame(data_sub)

data_sub2 = data_sub

data_sub2['Value'] = data_sub2['Movie'] + data_sub2['TV Show']
data_sub2 = data_sub2.reset_index()

df_polar = data_sub2.sort_values(by='month_name_added',ascending=False)

upperLimit = 30
lowerLimit = 1
labelPadding = 30

max = df_polar['Value'].max()
slope = (max - lowerLimit) / max
heights = slope * df_polar.Value + lowerLimit

width = 2*np.pi / len(df_polar.index)

indexes = list(range(1, len(df_polar.index)+1))
angles = [element * width for element in indexes]
print(angles)

def genre_heatmap(df, title):
    df['genre'] = df['listed_in'].apply(lambda x :  x.replace(' ,',',').replace(', ',',').split(',')) 
    Types = []
    for i in df['genre']: Types += i
    Types = set(Types)
    print("There are {} types in the Netflix {} Dataset".format(len(Types),title))    
    test = df['genre']

df_tv = df[df["type"] == "TV Show"]
df_movies = df[df["type"] == "Movie"]

genre_heatmap(df_movies, 'Movie')

data = df.groupby('first_country')[['first_country','count']].sum().sort_values(by='count',ascending=False).reset_index()[:10]
data = data['first_country']
df_heatmap = df.loc[df['first_country'].isin(data)]
df_heatmap = pd.crosstab(df_heatmap['first_country'],df_heatmap['target_ages'],normalize = "index").T

print(df_movies)
print(df_tv)

data = df_movies.groupby('first_country')[['first_country','count']].sum().sort_values(by='count',ascending=False).reset_index()[:10]
data = data['first_country']
df_loli = df_movies.loc[df_movies['first_country'].isin(data)]

loli = df_loli.groupby('first_country')[['release_year','year_added']].mean().round()
ordered_df = loli.sort_values(by='release_year')
ordered_df_rev = loli.sort_values(by='release_year',ascending=False)

data = df_tv.groupby('first_country')[['count']].sum().sort_values(by='count',ascending=False).reset_index()[:10]
data = data['first_country']
df_loli = df_tv.loc[df_tv['first_country'].isin(data)]
loli = df_loli.groupby('first_country')[['release_year','year_added']].mean().round()

ordered_df = loli.sort_values(by='release_year')
ordered_df_rev = loli.sort_values(by='release_year',ascending=False)
us_ind = df[(df['first_country'] == 'USA') | (df['first_country'] == 'India' )]

df = df._to_pandas()

data_sub = df.groupby('first_country')['year_added'].value_counts().unstack().fillna(0).loc[['USA','India']].cumsum(axis=0).T
df = pd.DataFrame(df)
data_sub = pd.DataFrame(data_sub)

us_ind = df[(df['first_country'] == 'USA') | (df['first_country'] == 'India' )]

df = df._to_pandas()

data_sub = df.groupby('first_country')['year_added'].value_counts().unstack().fillna(0).loc[['USA','India']].cumsum(axis=0).T

df = pd.DataFrame(df)
data_sub = pd.DataFrame(data_sub)

data_sub.insert(0, "base", np.zeros(len(data_sub)))
data_sub = data_sub.add(-us_ind['year_added'].value_counts()/2, axis=0)
text = str(list(df['title'])).replace(',', '').replace('[', '').replace("'", '').replace(']', '').replace('.', '')
