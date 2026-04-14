import pandas as pd

df = pd.read_csv("data/complaints.csv")

df = df.drop_duplicates()
df = df.dropna(subset=['state', 'issue'])

df['ticket_created'] = pd.to_datetime(df['ticket_created'], errors='coerce')
df['month'] = df['ticket_created'].dt.month

df['issue'] = df['issue'].str.lower()

df.to_csv("data/cleaned.csv", index=False)

print("Data cleaned successfully!")
