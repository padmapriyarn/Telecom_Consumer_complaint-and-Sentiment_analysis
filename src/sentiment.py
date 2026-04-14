import pandas as pd
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("data/comments.csv")

df['sentiment'] = df['comment'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

tfidf = TfidfVectorizer(max_features=50)
X = tfidf.fit_transform(df['comment'].astype(str))

tfidf_df = pd.DataFrame(X.toarray(), columns=tfidf.get_feature_names_out())

final_df = pd.concat([df, tfidf_df], axis=1)

final_df.to_csv("data/sentiment.csv", index=False)

print("Sentiment + TF-IDF done!")