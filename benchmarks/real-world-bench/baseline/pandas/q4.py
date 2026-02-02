import pandas as pd

path = "/root/KaggleDatasets/"

train_df = pd.read_csv(path + 'train_.csv')
test_df = pd.read_csv(path + 'test_.csv')

print(train_df.info())
print(train_df.head())
print(test_df.head())
print(len(train_df), len(test_df))

LABEL_COLUMNS = ['cohesion', 'syntax', 'vocabulary', 'phraseology', 'grammar', 'conventions']
texts = train_df.sample(frac=1, random_state=420).head(4)
train_df['total_score'] = train_df[LABEL_COLUMNS].sum(axis=1)
lowest_df = train_df.sort_values('total_score').head(4)
train_df['total_score'] = train_df[LABEL_COLUMNS].sum(axis=1)
highest_df = train_df.sort_values('total_score', ascending=False).head(4)
train_df['word_count'] = train_df.full_text.apply(lambda x: len(x.split()))
print(train_df['word_count'].mean(numeric_only=True))
print(train_df['word_count'].max())
