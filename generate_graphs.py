import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data if needed
nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
df = pd.read_csv("patient_data.csv")

# Clean text function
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

# Plot 1: Disease Distribution
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='Disease', order=df['Disease'].value_counts().index)
plt.title('Distribution of Diseases in Dataset')
plt.xlabel('Disease')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('disease_distribution.png')
plt.show()

# Prepare data
X = df['Cleaned_Symptoms']
y = df['Disease']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Vectorization
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced')
model.fit(X_train_vect, y_train)

# Predict
y_pred = model.predict(X_test_vect)

# Classification report
print(classification_report(y_test, y_pred))

# Plot 2: Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# Plot 3: Model Metrics (Precision, Recall, F1 per class)
from sklearn.metrics import precision_recall_fscore_support
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average=None, labels=model.classes_)

metrics_df = pd.DataFrame({
    'Disease': model.classes_,
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1
})

plt.figure(figsize=(12, 6))
metrics_df.set_index('Disease').plot(kind='bar', figsize=(12, 6))
plt.title('Precision, Recall, and F1-Score per Disease')
plt.ylabel('Score')
plt.xlabel('Disease')
plt.xticks(rotation=45)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('model_metrics.png')
plt.show()

# Plot 4: Feature Importance Heatmap
feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_

# Get top 20 features overall
importance = np.abs(coefficients).sum(axis=0)
top_indices = np.argsort(importance)[-20:]
top_features = feature_names[top_indices]

# Heatmap for top features across classes
plt.figure(figsize=(12, 8))
sns.heatmap(coefficients[:, top_indices], annot=True, fmt='.2f', cmap='RdYlBu_r', 
            xticklabels=top_features, yticklabels=model.classes_)
plt.title('Feature Importance Heatmap (Top 20 Features)')
plt.xlabel('Features')
plt.ylabel('Disease Classes')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('feature_importance_heatmap.png')
plt.show()

print("Graphs saved as PNG files: disease_distribution.png, confusion_matrix.png, model_metrics.png, feature_importance_heatmap.png")