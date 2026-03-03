# 📌 Product Attribute Extraction — AI/NLP Pipeline

## 📖 Overview

This project implements an end-to-end AI/NLP pipeline that converts unstructured product descriptions into structured product attributes.

Given a free-text fashion product description, the system extracts attributes such as:

- Category  
- Silhouette  
- Fabric  
- Neckline  
- Sleeve  
- Length  
- Embellishment  
- Color  

The solution includes:

- Labeled dataset (60 samples)
- Machine Learning model training
- Evaluation metrics
- REST API endpoint for inference
- Model persistence and deployment-ready structure

---

## 🧠 Problem Statement

E-commerce product descriptions are typically unstructured text. For analytics, search, filtering, and recommendations, structured attributes are required.

### Example

**Input:**

```
Elegant lace mermaid wedding dress with long sleeves in ivory
```

**Output:**

```json
{
  "category": "wedding dress",
  "silhouette": "mermaid",
  "fabric": "lace",
  "neckline": null,
  "sleeve": "long sleeves",
  "length": null,
  "embellishment": null,
  "color": ["ivory"]
}
```

This is formulated as a **multi-output text classification problem**.

---

## 🗂 Dataset

- Total samples: **60 labeled product descriptions**
- Train/Test split: ~83% train / 17% test

Each sample contains:

```json
{
  "description": "...",
  "category": "...",
  "silhouette": "...",
  "fabric": "...",
  "neckline": "...",
  "sleeve": "...",
  "length": "...",
  "embellishment": "...",
  "color": ["..."]
}
```

Attribute values are curated from a controlled vocabulary to maintain consistency.

---

## ⚙️ Approach

### 1️⃣ Text Representation — TF-IDF

We use **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert text descriptions into numerical feature vectors.

TF-IDF helps:

- Assign higher importance to discriminative words (e.g., "mermaid", "chiffon")
- Reduce weight of common words (e.g., "dress", "gown")

---

### 2️⃣ Model Training — Logistic Regression

Since multiple attributes must be predicted, we trained:

> One independent classifier per attribute (8 models total)

Each attribute (e.g., silhouette, fabric, sleeve) is treated as a separate multi-class classification problem.

Model used:

- Logistic Regression
- TF-IDF features
- scikit-learn implementation

Models are saved using `joblib` for reuse during inference.

---

### 3️⃣ Evaluation

Evaluation is performed on the test split.

Metrics reported:

- Attribute-level classification report
- Precision
- Recall
- F1-score
- Overall macro F1 score

Example (varies slightly depending on split):

**Overall F1 Score ≈ 0.85 – 0.92**

---

## 📊 Common Failure Cases

The model may struggle in the following situations:

- Unseen attribute values (e.g., new colors not in training data)
- Synonyms not present in training vocabulary
- Multiple colors in one description
- Very short or vague descriptions
- Ambiguous wording (e.g., "flowy design")

These limitations are expected due to small dataset size and classical ML approach.

---

## 🌐 API Implementation

A FastAPI backend exposes the trained model via REST API.

### Endpoint

```
POST /extract
```

### Request Body

```json
{
  "description": "Velvet mermaid evening gown with sweetheart neckline in emerald"
}
```

### Response

```json
{
  "category": "evening gown",
  "silhouette": "mermaid",
  "fabric": "velvet",
  "neckline": "sweetheart neckline",
  "sleeve": null,
  "length": null,
  "embellishment": null,
  "color": ["emerald"]
}
```

Swagger UI available at:

```
http://127.0.0.1:8000/docs
```

---

## 🏗 Project Structure

```
product-attribute-extractor/
│
├── data/
│   └── train.json
│
├── models/
│   ├── vectorizer.pkl
│   ├── silhouette_model.pkl
│   ├── fabric_model.pkl
│   └── ...
│
├── src/
│   ├── train_model.py
│   ├── extractor.py
│   └── evaluation.py
│
├── api/
│   └── main.py
│
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Train the Model

```bash
python src/train_model.py
```

### 3️⃣ Run API Server

```bash
uvicorn api.main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

---

## 📦 Technologies Used

- Python 3.11
- scikit-learn
- pandas
- joblib
- FastAPI
- Uvicorn

---

## 🔮 Future Improvements

- Increase dataset size for better generalization
- Use Named Entity Recognition (NER)
- Try Transformer-based models (e.g., BERT)
- Add support for multi-label color prediction
- Deploy using Docker
