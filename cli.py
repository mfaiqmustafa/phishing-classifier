import os
import joblib

# Step 1: Load the saved vectorizer and trained model
print("Loading model and vectorizer...")

vectorizer_path = os.path.join("models", "tfidf_vectorizer.pkl")
model_path = os.path.join("models", "phishing_classifier.pkl")

vectorizer = joblib.load(vectorizer_path)
model = joblib.load(model_path)

print("Ready! Type a message to analyze.")
print("Type 'quit' or 'exit' to stop.\n")

# Step 2: Continuous input loop
while True:
    # Get user input
    user_input = input("Enter message: ").strip()
    
    # Allow user to exit
    if user_input.lower() in ['quit', 'exit']:
        print("Shutting down. Stay safe!")
        break
    
    # Skip empty inputs
    if not user_input:
        print("Please enter some text.\n")
        continue
    
    # Step 3: Transform the input text using the SAME vectorizer
    # IMPORTANT: We use .transform(), NOT .fit_transform()
    # because the vectorizer was already trained on our dataset
    input_vector = vectorizer.transform([user_input])
    
    # Step 4: Predict
    prediction = model.predict(input_vector)[0]
    
    # Step 5: Display result
    if prediction == 1:
        print(">>> RESULT: PHISHING <<<")
        print("⚠️  This message shows signs of malicious intent.\n")
    else:
        print(">>> RESULT: SAFE <<<")
        print("✅ This message appears legitimate.\n")