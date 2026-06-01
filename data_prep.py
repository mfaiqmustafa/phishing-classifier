import pandas as pd
import os

# Step 1: Load the raw dataset
# The file is tab-separated with no header row
file_path = os.path.join("data", "SMSSpamCollection")
df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'text'])

print(f"Loaded {len(df)} rows.")

# Step 2: Clean the data
# Drop any rows with missing values
df = df.dropna()

# Remove duplicate messages
df = df.drop_duplicates(subset=['text'])

# Step 3: Convert labels to binary integers
# ham (safe) = 0, spam (phishing/malicious) = 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Step 4: Save the cleaned data
output_path = os.path.join("data", "cleaned_data.csv")
df.to_csv(output_path, index=False)

print(f"Cleaned data saved to {output_path}")
print(f"Final dataset shape: {df.shape}")
print(df.head())