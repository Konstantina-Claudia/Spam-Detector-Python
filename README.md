-------------------------------------------------------------------
# SPAM Detector Python
-------------------------------------------------------------------
This project uses **Machine Learning (ML)** and **Natural Language Processing (NLP)** to automatically detect spam messages in text. 
User-entered messages are classified into two categories:

- `spam`: advertising, unsolicited or suspicious messages;
- `ham`: normal, non-advertising messages;

The model is trained on a small dataset, converts text into numeric vectors using **Bag of Words** and uses **Multinomial Naive Bayes** for classification.

-------------------------------------------------------------------

<img width="6500" height="4000" alt="ArchitectureWhite" src="https://github.com/user-attachments/assets/be57c878-b9e6-4491-ae6d-61acb83b9ba6" />

-------------------------------------------------------------------
# Running Instructions
-------------------------------------------------------------------

>Install Python and required libraries using requirements.txt:

1. First, create a virtual environment (recommended to avoid conflicts):

python -m venv venv


2. Activate the virtual environment:

>For Windows:

.\venv\Scripts\activate


>For Mac/Linux:

source venv/bin/activate


3. Install dependencies from requirements.txt:

pip install -r requirements.txt


>Alternatively, you can install the libraries manually with:

pip install pandas scikit-learn


>Run the program in the terminal:

python test.py


>Enter new messages and check classification:

Enter a message: Win an iPhone
Prediction: spam


>To stop the program:

stop

-------------------------------------------------------------------
# How the Model Decides
-------------------------------------------------------------------

spam: if the message contains words frequently found in spam (Win, Click, Offer).

ham: for normal, non-advertising messages.

The algorithm does not use hard-coded rules; it learns patterns from the training data.

-------------------------------------------------------------------
# Possible Improvements
-------------------------------------------------------------------

>Increase the size of the training dataset.

>Use TF-IDF instead of CountVectorizer for better feature weighting.

>Try more advanced algorithms: Logistic Regression, SVM, or neural networks.

>Save/load the model using joblib for reuse.

>Add a graphical interface (GUI) for easier interaction.

>Display probabilities for predictions to explain model decisions.

-------------------------------------------------------------------
# Conclusion
-------------------------------------------------------------------

This project demonstrates a practical application of Machine Learning and NLP for automatic text classification.
It showcases the full workflow: data -> vectorization -> model training -> inference -> output

-------------------------------------------------------------------
# How It Works (Example Code)
-------------------------------------------------------------------

The main steps of the project:

```python
# Vectorize messages
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X, y)

# Test a new message
prediction = model.predict(vectorizer.transform(["Win a prize!"]))
print(prediction)  # Output: 'spam'
