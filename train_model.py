import pandas as pd
import numpy as np
import os
import joblib
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Step 1: Load the vectorized data and labels
print("Loading vectorized data...")
X = sparse.load_npz(os.path.join("data", "vectorized_data.npz"))
y = pd.read_csv(os.path.join("data", "labels.csv"))['label']

print(f"Data shape: {X.shape}")
print(f"Labels shape: {y.shape}")

# Step 2: Split into training and testing sets
# 80% for training, 20% for testing
# random_state=42 ensures we get the same split every time (reproducible)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Step 3: Initialize and train the classifier
# MultinomialNB is perfect for text classification with word counts/frequencies
print("\nTraining the Multinomial Naive Bayes classifier...")
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 4: Evaluate the model on the test set
print("\nEvaluating on test set...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("\n" + "="*40)
print("MODEL PERFORMANCE")
print("="*40)
print(f"Accuracy:  {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}  ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f}  ({recall*100:.2f}%)")
print("="*40)

# What these numbers mean:
# Accuracy  = Overall correct predictions
# Precision = Of all messages flagged as spam, how many actually were spam?
# Recall    = Of all actual spam messages, how many did we catch?

# Step 5: Save the trained model
model_path = os.path.join("models", "phishing_classifier.pkl")
joblib.dump(model, model_path)
print(f"\nTrained model saved to {model_path}")