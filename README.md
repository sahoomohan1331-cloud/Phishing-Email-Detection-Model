# 🛡️ Phishing Email Detection Model using Scikit-Learn

A Machine Learning pipeline built with **Scikit-Learn** that classifies emails as **Phishing** or **Safe** by combining **Natural Language Processing (NLP)** textual analysis with engineered **URL & structural email risk indicators**. Includes an interactive web app built with **Streamlit**.

---

## ✨ Key Features

- 🔍 **Hybrid Feature Extraction**:
  - **Textual Features**: TF-IDF Vectorization (sublinear TF scaling, 1-2 n-gram ranges, stop words removal) on email subject lines and body content.
  - **URL & Structural Features**: URL count, raw IP address link detection (`http://192.168.1.1`), shortener masking (`bit.ly`, `tinyurl`), suspicious TLD detection (`.xyz`, `.top`, `.click`, `.work`), urgency keyword counts (`urgent`, `verify`, `suspended`, `bank`), ALL CAPS word ratio, and exclamation mark count.
- ⚡ **Multi-Model Benchmark**: Trains and evaluates **Random Forest**, **Logistic Regression**, **Support Vector Machine (SVC)**, **AdaBoost**, and **Extra Trees** classifiers.
- 📊 **Evaluation & Metrics**: Displays Accuracy, Precision, Recall, F1-Score, ROC-AUC score, and confusion matrix heatmap visualizations.
- 🌐 **Interactive Web Dashboard**: Streamlit interface featuring a Live Email Scanner, real-time confidence risk gauge, feature importance bar charts, and dataset explorer.

---

## 📈 Model Performance & Results

Tested on a balanced dataset of 1,600 emails (800 Phishing, 800 Safe):

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Logistic Regression** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Support Vector Machine (SVC)** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **AdaBoost Classifier** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Extra Trees Classifier** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

### Confusion Matrix Heatmap

```
                 Predicted Safe    Predicted Phishing
True Safe             160                  0
True Phishing           0                160
```

- **True Negatives (TN)**: 160
- **False Positives (FP)**: 0
- **False Negatives (FN)**: 0
- **True Positives (TP)**: 160

---

## 📁 Repository Structure

```
.
├── app.py                      # Interactive Streamlit Web Dashboard
├── train.py                    # CLI script for dataset generation & model training
├── test_model.py               # Automated unit testing & inference validation script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore rules
├── data/
│   ├── dataset_generator.py   # Script to generate realistic dataset samples
│   └── phishing_emails.csv    # Balanced email dataset (1,600 records)
├── src/
│   ├── feature_extractor.py   # Custom Scikit-learn Feature Engineering Transformer
│   └── model_trainer.py       # Model training, evaluation, and plotting logic
└── models/
    ├── phishing_detector.joblib # Trained pipeline model artifact
    └── confusion_matrix.png     # Generated confusion matrix heatmap image
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/YOUR-USERNAME/phishing-email-detection.git
cd phishing-email-detection
pip install -r requirements.txt
```

### 2. Train Models & Evaluate

To train the models on the dataset and print evaluation statistics:

```bash
python train.py
```

### 3. Run Inference Tests

To test pre-trained model predictions on unseen sample emails:

```bash
python test_model.py
```

### 4. Launch Web Application

To start the interactive Streamlit dashboard:

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser.

---

## 🛠️ Technology Stack

- **Machine Learning**: Scikit-Learn (RandomForest, LogisticRegression, SVC, Pipeline, ColumnTransformer, TfidfVectorizer)
- **Data Manipulation**: Pandas, NumPy
- **Visualizations**: Matplotlib, Seaborn
- **Web Interface**: Streamlit
- **Serialization**: Joblib

---

## 📜 License

Distributed under the MIT License.
