from googleapiclient.discovery import build
import pandas as pd

API_KEY = "AIzaSyBlBFk8zjIk2EcnGkZ50S6nVBx_XTk0qHs"

youtube = build('youtube', 'v3', developerKey=API_KEY)

df = pd.read_csv("data/videos.csv")

comments = []

for vid in df['video_id']:
    try:
        req = youtube.commentThreads().list(
            part="snippet",
            videoId=vid,
            maxResults=20
        )
        res = req.execute()

        for item in res['items']:
            text = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(text)
    except:
        continue

pd.DataFrame(comments, columns=["comment"]).to_csv("data/comments.csv", index=False)

print("Comments collected!")