import joblib

# Load models once
vectorizer = joblib.load("models/vectorizer.pkl")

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

models = {}
for attr in attributes:
    models[attr] = joblib.load(f"models/{attr}_model.pkl")


def extract_attributes(description: str):
    X = vectorizer.transform([description])

    result = {}
    for attr in attributes:
        prediction = models[attr].predict(X)[0]
        result[attr] = None if prediction == "None" else prediction

    # convert color to list format
    if result["color"]:
        result["color"] = [result["color"]]
    else:
        result["color"] = []

    return result