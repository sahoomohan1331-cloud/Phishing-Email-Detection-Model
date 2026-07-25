import pandas as pd
from src.model_trainer import load_model
from src.feature_extractor import extract_structural_features_from_dict

def test_predictions():
    pipeline = load_model("models/phishing_detector.joblib")
    
    test_emails = [
        {
            "name": "Legitimate Team Update",
            "subject": "Sprint Review Meeting & Notes",
            "body": "Hi team, please find attached the notes for our sprint review on GitHub: https://github.com/company/repo/pull/12",
            "urls": "https://github.com/company/repo/pull/12",
            "expected": 0
        },
        {
            "name": "Phishing Credential Harvest",
            "subject": "URGENT: Verify your bank account credentials immediately",
            "body": "Your bank account has been suspended due to unauthorized access attempt. Verify identity now: http://192.168.1.100/login",
            "urls": "http://192.168.1.100/login",
            "expected": 1
        }
    ]

    print("Running Verification Inference Tests...\n")
    for test in test_emails:
        df = pd.DataFrame([test])
        pred = pipeline.predict(df)[0]
        prob = pipeline.predict_proba(df)[0][1] if hasattr(pipeline, "predict_proba") else (1.0 if pred==1 else 0.0)
        label_str = "PHISHING" if pred == 1 else "SAFE"
        status = "PASSED" if pred == test["expected"] else "FAILED"
        print(f"[{status}] Email: '{test['name']}' -> Predicted: {label_str} (Phishing Prob: {prob*100:.1f}%)")

if __name__ == "__main__":
    test_predictions()
