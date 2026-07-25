import os
import pandas as pd
from data.dataset_generator import generate_phishing_dataset
from src.model_trainer import train_and_evaluate_all, save_model, generate_confusion_matrix_plot

def main():
    dataset_path = "data/phishing_emails.csv"
    
    if not os.path.exists(dataset_path):
        print("Dataset not found. Generating realistic dataset...")
        df = generate_phishing_dataset(num_samples=1600, output_path=dataset_path)
    else:
        print(f"Loading dataset from '{dataset_path}'...")
        df = pd.read_csv(dataset_path)

    print(f"\n=======================================================")
    print(f"       PHISHING EMAIL DETECTION MODEL TRAINING         ")
    print(f"=======================================================\n")
    print(f"Total Dataset Samples: {len(df)}")
    print(f"Class Distribution:\n{df['label'].value_counts().rename({1: 'Phishing', 0: 'Safe'})}\n")

    results, best_model_name, X_train, X_test, y_train, y_test = train_and_evaluate_all(df)

    print("-" * 75)
    print(f"{'Model Algorithm':<30} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 75)

    for name, res in results.items():
        print(f"{name:<30} | {res['accuracy']:.4f}     | {res['precision']:.4f}    | {res['recall']:.4f}    | {res['f1_score']:.4f}")
    
    print("-" * 75)

    print(f"\n[BEST MODEL] Best Performing Model: {best_model_name}")
    best_res = results[best_model_name]
    print(f"Accuracy: {best_res['accuracy']*100:.2f}%")
    print(f"ROC-AUC Score: {best_res['roc_auc']:.4f}")
    
    print("\nDetailed Classification Report:")
    print(best_res['classification_report'])

    print("\nConfusion Matrix [TN, FP / FN, TP]:")
    print(best_res['confusion_matrix'])

    # Save Confusion Matrix plot
    cm_plot_path = "models/confusion_matrix.png"
    generate_confusion_matrix_plot(best_res['confusion_matrix'], best_model_name, save_path=cm_plot_path)
    print(f"\nSaved confusion matrix heatmap plot to '{cm_plot_path}'.")

    # Save best model
    save_model(best_res['pipeline'], "models/phishing_detector.joblib")
    print("\nTraining completed successfully!\n")

if __name__ == "__main__":
    main()
