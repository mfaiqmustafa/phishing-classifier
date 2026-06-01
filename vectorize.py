import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# Step 1: Load the cleaned data
input_path = os.path.join("data", "cleaned_data.csv")
df = pd.read_csv(input_path)

print(f"Loaded {len(df)} rows of cleaned data.")

# Step 2: Initialize the TfidfVectorizer
# max_features=3000 keeps only the top 3000 most important words
# stop_words='english' removes common words like "the", "and", "is"
vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')

# Step 3: Fit and transform the text data into a numerical matrix
X = vectorizer.fit_transform(df['text'])
y = df['label']

print(f"Vectorized data shape: {X.shape}")
print(f"Each message is now represented by {X.shape[1]} numerical features.")

# Step 4: Save the vectorizer for later use (we need it in Phase 5!)
os.makedirs("models", exist_ok=True)
vectorizer_path = os.path.join("models", "tfidf_vectorizer.pkl")
joblib.dump(vectorizer, vectorizer_path)
print(f"Vectorizer saved to {vectorizer_path}")

# Step 5: Save the vectorized data
# We use scipy to save the sparse matrix efficiently
from scipy import sparse
matrix_path = os.path.join("data", "vectorized_data.npz")
sparse.save_npz(matrix_path, X)
print(f"Vectorized matrix saved to {matrix_path}")

# Save labels separately
labels_path = os.path.join("data", "labels.csv")
y.to_csv(labels_path, index=False)
print(f"Labels saved to {labels_path}")