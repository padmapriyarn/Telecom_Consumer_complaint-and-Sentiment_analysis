import pandas as pd
from sklearn.cluster import KMeans

df = pd.read_csv("data/cleaned.csv")
sent = pd.read_csv("data/sentiment.csv")

features = df.groupby(['state', 'month']).size().reset_index(name='complaint_count')

features['avg_sentiment'] = sent['sentiment'].mean()

kmeans = KMeans(n_clusters=3)
features['cluster'] = kmeans.fit_predict(features[['complaint_count']])

features.to_csv("data/features.csv", index=False)

print("Features created!")
print(features.head())