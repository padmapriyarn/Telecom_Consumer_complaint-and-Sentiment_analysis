import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/features.csv")

pivot = df.pivot_table(values='complaint_count', index='state', columns='month')

sns.heatmap(pivot)
plt.show()

df.groupby('month')['complaint_count'].sum().plot()
plt.show()