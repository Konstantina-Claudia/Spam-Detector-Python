import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ==============================
# 1. Training Data
# ==============================
data = {
    "text": [
        "Win money fast",
        "Special offer today only",
        "Hello, how are you?",
        "See you at school tomorrow",
        "Click here for a prize",
        "Let's play football tonight"
    ],
    "label": ["spam", "spam", "ham", "ham", "spam", "ham"]
}

df = pd.DataFrame(data)

# ==============================
# 2. Text Vectorization (Bag of Words)
# ==============================
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# ==============================
# 3. Machine Learning Model
# ==============================
model = MultinomialNB()
model.fit(X, y)

print("Model trained successfully!")
print("SPAM Detector - Machine Learning")
print("---------------------------------")

# ==============================
# 4. Interactive Testing
# ==============================
while True:
    message = input("Enter a message (or 'stop' to exit): ")

    if message.lower() == "stop":
        print("Program exited.")
        break

    message_vectorized = vectorizer.transform([message])
    prediction = model.predict(message_vectorized)

    print("Prediction:", prediction[0])
    print()
