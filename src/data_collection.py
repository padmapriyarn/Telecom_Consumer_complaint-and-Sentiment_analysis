import requests
import pandas as pd

url = "https://opendata.fcc.gov/resource/3xyp-aqkj.json?$limit=5000"

data = requests.get(url).json()
df = pd.DataFrame(data)

df.to_csv("data/complaints.csv", index=False)

print("Complaint data collected!")
print(df.head())