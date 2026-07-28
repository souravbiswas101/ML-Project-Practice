from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

texts = [
    "Win money now",
    "Hello friend how are you",
    "Free prize claim now",
    "Let's meet tomorrow"
]

labels = [1, 0, 1, 0]  # 1 = spam, 0 = not spam

model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("nb", MultinomialNB())
])

model.fit(texts, labels)

prediction = model.predict(["win money now"])
print(prediction)