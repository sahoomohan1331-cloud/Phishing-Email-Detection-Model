import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

from src.feature_extractor import build_preprocessor

def get_candidate_classifiers():
    """Returns a dictionary of Scikit-learn classification models."""
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Support Vector Machine (SVC)": SVC(kernel='linear', random_state=42),
        "AdaBoost Classifier": AdaBoostClassifier(n_estimators=100, random_state=42),
        "Extra Trees Classifier": ExtraTreesClassifier(n_estimators=100, random_state=42)
    }

def train_and_evaluate_all(df, test_size=0.2, random_state=42):
    """
    Trains multiple Scikit-learn models using the preprocessor pipeline.
    Evaluates each model and returns results dictionary.
    """
    X = df[['subject', 'body', 'urls']]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = get_candidate_classifiers()
    results = {}
    best_score = -1.0
    best_model_name = None
    best_pipeline = None

    for name, clf in models.items():
        preprocessor = build_preprocessor()
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])

        # Train model
        pipeline.fit(X_train, y_train)

        # Predict
        y_pred = pipeline.predict(X_test)
        
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        elif hasattr(pipeline, "decision_function"):
            y_prob = pipeline.decision_function(X_test)
        else:
            y_prob = y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        clf_rep = classification_report(y_test, y_pred, target_names=["Safe", "Phishing"])

        results[name] = {
            "pipeline": pipeline,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm,
            "roc_auc": auc,
            "classification_report": clf_rep,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob
        }

        if acc > best_score:
            best_score = acc
            best_model_name = name
            best_pipeline = pipeline

    return results, best_model_name, X_train, X_test, y_train, y_test

def save_model(pipeline, model_path="models/phishing_detector.joblib"):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Saved trained pipeline model to '{model_path}'.")

def load_model(model_path="models/phishing_detector.joblib"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' not found.")
    return joblib.load(model_path)

def generate_confusion_matrix_plot(cm, model_name, save_path=None):
    """Generates a styled confusion matrix heatmap visualization."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', cbar=False,
                xticklabels=['Safe', 'Phishing'],
                yticklabels=['Safe', 'Phishing'],
                annot_kws={"size": 14, "weight": "bold"}, ax=ax)
    
    ax.set_title(f"Confusion Matrix: {model_name}", fontsize=14, pad=12, fontweight='bold')
    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=8)
    ax.set_ylabel("True Label", fontsize=12, labelpad=8)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    return fig
