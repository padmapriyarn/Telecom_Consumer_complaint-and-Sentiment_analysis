from googleapiclient.discovery import build
import pandas as pd

API_KEY = "AIzaSyBlBFk8zjIk2EcnGkZ50S6nVBx_XTk0qHs"

youtube = build('youtube', 'v3', developerKey=API_KEY)

req = youtube.search().list(
    part="snippet",
    q="telecom complaints spam calls internet issues",
    maxResults=5,
    type="video"
)

res = req.execute()

videos = []

for item in res['items']:
    videos.append({
        "title": item['snippet']['title'],
        "video_id": item['id']['videoId']
    })

df = pd.DataFrame(videos)
df.to_csv("data/videos.csv", index=False)

print("YouTube videos collected!")
print(df.head())