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
df = pd.read_csv(path + "adidas_.csv")

print(df.info())
print(df.head())
print(df.isna().sum())
print(df.shape)
print(df.info())
print(df.corr(numeric_only=True))
print(df.describe().T)

print(100 * (df['original_price'].isna().sum() / len(df)))

df.dropna(inplace=True, axis=0)
print(df.isna().sum())

df.drop([ 'brand', 'country', 'language', 'source_website', 'images', 'crawled_at', 'url', 'sku', 'currency','source', 'description'], axis=1, inplace=True)
print(df.head())

df['original_price'] = df['original_price'].str.split('$')
df['original_price'] = df['original_price'].str[1]
print(df.head())
print(df.shape)
print(df.dtypes)

df['Category'] = df['breadcrumbs'].str.split("/")
df['Category'] = df['Category'].str[0]
df['Product_Type'] = df['breadcrumbs'].str.split("/")
df['Product_Type'] = df['Product_Type'].str[1]
df.drop(['breadcrumbs', 'category'], axis=1, inplace=True)
df['original_price'] = df['original_price'].astype('int64')
print(df.dtypes)

print(df['name'].nunique())
print(df['name'].value_counts()[:10])
print(df['name'].value_counts()[:5])
print(df['selling_price'].nunique())
print(df['selling_price'].value_counts()[:15])
print(df['selling_price'].value_counts()[:5])
print("The Maximun Selling Price is:",df['selling_price'].max(),"USD")
print("The Minimum Selling Price is:",df['selling_price'].min(),"USD")
print("The Average Selling Price is:",round(df['selling_price'].mean(),2),"USD")
print(set(df['selling_price'].sort_values(ascending=False)[:30].values))
print(set(df['selling_price'].sort_values()[:40].values))
print(df['original_price'].nunique())
print(df['original_price'].value_counts()[:15])
print(df['original_price'].value_counts()[:5])
print("The Maximun Original Price is:",df['original_price'].max(),"USD")
print("The Minimum Original Price is:",df['original_price'].min(),"USD")
print("The Average Original Price is:",round(df['original_price'].mean(),2),"USD")
print(set(df['original_price'].sort_values(ascending=False)[:80].values))
print(set(df['original_price'].sort_values().values[:100]))

df['Discount'] = df['original_price'] - df['selling_price']
print(df['Discount'].nunique())
print(list(set(df['Discount'].unique()))[-15::])
print(list(set(df['Discount'].unique()))[:15])

print(df['Discount'].value_counts()[:15])
print(df['Discount'].value_counts()[:5])

labels = df['Discount'].value_counts().head(15).index
_ = df['Discount'].value_counts().head(15).values

df['Discount(%)'] = round(((df['original_price'] - df['selling_price']) / (df['original_price']))*100,2)
print(df['Discount(%)'].nunique())

top_discount_percnet = list(set(df['Discount(%)'].unique()))
print(top_discount_percnet.sort(reverse=True))
print(top_discount_percnet[:15])

least_discount_percnet = list(set(df['Discount(%)'].unique()))
print(least_discount_percnet.sort(reverse=False))
print(least_discount_percnet[:15])

print(df['Discount(%)'].value_counts().head(15))

print(df['Discount(%)'].value_counts().head(5))

labels = df['Discount(%)'].value_counts().head(15).index
_=df['Discount(%)'].value_counts().head(15).values

print(df['color'].unique())
print(df['color'].nunique())
print(df['color'].value_counts())

labels = df['color'].value_counts().index
_ = x=df['color'].value_counts().values

print(df.groupby(['Category','color']).size()['Kids'])
print(df.groupby(['Category','color']).size()['Women'])
print(df.groupby(['Category','color']).size()['Men'])
print(df['availability'].unique())
print(df['availability'].nunique())
print(df['availability'].value_counts())
print(df['Product_Type'].unique())
print(df['Product_Type'].nunique())
print(df['Product_Type'].value_counts())
print(df['Product_Type'].value_counts())

labels = df['Product_Type'].value_counts().index
_ = df['Product_Type'].value_counts().values

print(df.groupby(['Product_Type', 'Category']).max()['selling_price'])
print(df.groupby(['Product_Type', 'Category']).min()['selling_price'])
print(df.groupby(['Product_Type', 'Category']).mean(numeric_only=True)['selling_price'])
print(df['Category'].unique())
print(df['Category'].nunique())
print(df['Category'].value_counts())
print(df['Category'].value_counts().head(5))

labels = df['Category'].value_counts().head(5).index
_ = df['Category'].value_counts().head(5).values

print(df['average_rating'].unique())
print(df['average_rating'].nunique())
print(df['average_rating'].value_counts())
print(df['average_rating'].value_counts().head(5))

labels = df['average_rating'].value_counts().head(5).index
_ = df['average_rating'].value_counts().head(5).values

print(df['average_rating'].max())
print(df['average_rating'].min())
print(round(df['average_rating'].mean(),2))
print(df.groupby(['Product_Type', 'Category']).max()['average_rating'])
print(df.groupby(['Product_Type', 'Category']).min()['average_rating'])
print(df['reviews_count'].nunique())
print(df['reviews_count'].value_counts().head(10))
print(df['average_rating'].value_counts().head(5))
print(df['reviews_count'].max())
print(df['reviews_count'].min())
print(round(df['reviews_count'].mean(),2))
print(df.groupby(['Product_Type', 'Category']).max()['reviews_count'])
print(df.groupby(['Product_Type', 'Category']).min()['reviews_count'])
