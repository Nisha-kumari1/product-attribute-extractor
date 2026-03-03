import json
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load dataset
with open("data/train.json", "r") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# Convert color list to string (simplify classification)
df["color"] = df["color"].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else None)

# Attributes to train
attributes = [
    "category",
    "silhouette",
    "fabric",
    "neckline",
    "sleeve",
    "length",
    "embellishment",
    "color"
]

# Split train/test
train_df, test_df = train_test_split(df, test_size=0.17, random_state=42)

print("Training samples:", len(train_df))
print("Test samples:", len(test_df))

# Create models directory
os.makedirs("models", exist_ok=True)

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_df["description"])
X_test = vectorizer.transform(test_df["description"])

joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nTraining models...\n")

for attr in attributes:
    y_train = train_df[attr].fillna("None")
    y_test = test_df[attr].fillna("None")

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print(f"--- {attr.upper()} ---")
    print(classification_report(y_test, y_pred))

    joblib.dump(clf, f"models/{attr}_model.pkl")

print("\nTraining complete. Models saved in /models folder.")