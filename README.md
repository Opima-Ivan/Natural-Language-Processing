# Natural Language Processing (NLP) — Text Classifier

A terminal-based machine learning project built in **Python** that classifies text locally using `scikit-learn`. Created to demonstrate end-to-end NLP workflows, from data preprocessing to local model deployment.

---

### ✨ Features
- **Text Preprocessing & Cleaning:** Prepares raw text data for vectorization using Python string/regex processing and `pandas`.
- **Machine Learning Pipeline:** Trains and evaluates a text classification model with `scikit-learn`.
- **Model Serialization:** Saves the trained model and vectorizer locally using `joblib` for fast inference without retraining.
- **Interactive CLI:** Run predictions directly from the terminal on custom text inputs.

---

### 🛠️ Tech Stack
- **Language:** Python 3
- **Libraries:** `scikit-learn`, `pandas`
- **Environment:** Fedora Workstation (Linux)

---

### 📂 Project Structure
```text
.
├── NLP_miniProject.py  # Model training and evaluation script
├── data.csv            # Dataset
└── README.md           # Project documentation
