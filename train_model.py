import pandas as pd
import re
import json
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
import pickle

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
df = pd.read_csv("patient_data.csv")

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)


# Clean symptoms
df['Cleaned_Symptoms'] = df['Symptoms'].apply(clean_text)

X = df['Cleaned_Symptoms']
y = df['Disease']

# Vectorization
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
X_vect = vectorizer.fit_transform(X)

# Evaluate model using cross-validation on the full dataset
model = LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced')
cv_scores = cross_val_score(model, X_vect, y, cv=5, scoring='accuracy')
accuracy = float(cv_scores.mean())

# Fit final model on all training data
model.fit(X_vect, y)

# Save model, vectorizer, and accuracy info
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
with open("model_info.json", "w", encoding="utf-8") as info_file:
    json.dump({"accuracy": accuracy * 100, "cv_scores": cv_scores.tolist()}, info_file)

print("✅ model.pkl and vectorizer.pkl created successfully!")
print(f"📊 Cross-validated Model Accuracy: {accuracy * 100:.2f}%")
print(f"📊 Individual CV scores: {[round(score * 100, 2) for score in cv_scores]}")
