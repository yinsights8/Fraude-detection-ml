import matplotlib.pyplot as plt
from fraud_detection.data.loader import load_data, prepare_features, split_data
from fraud_detection.features.preprocessing import balance_undersample
from fraud_detection.models.trainer import (
    train_decision_tree,
    train_random_forest,
    evaluate_model,
)
from fraud_detection.visualization.plots import plot_confusion_matrix

df = load_data("creditcard.csv")
print("Dataset shape:", df.shape)
print("Class distribution:")
print(df["Class"].value_counts(normalize=True))

X, y = prepare_features(df)
X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3)

print("\n--- Decision Tree ---")
dt_model = train_decision_tree(X_train, y_train)
dt_metrics, dt_pred = evaluate_model(dt_model, X_test, y_test)
print(f"Precision: {dt_metrics['precision']:.4f}")
print(f"Recall: {dt_metrics['recall']:.4f}")
print(f"F1-Score: {dt_metrics['f1_score']:.4f}")
print(f"ROC-AUC: {dt_metrics['roc_auc']:.4f}")
plot_confusion_matrix(dt_metrics["confusion_matrix"], "Decision Tree")

print("\n--- Random Forest (imbalanced) ---")
rf_model = train_random_forest(X_train, y_train, n_estimators=200, max_depth=5)
rf_metrics, rf_pred = evaluate_model(rf_model, X_test, y_test)
print(f"Precision: {rf_metrics['precision']:.4f}")
print(f"Recall: {rf_metrics['recall']:.4f}")
print(f"F1-Score: {rf_metrics['f1_score']:.4f}")
print(f"ROC-AUC: {rf_metrics['roc_auc']:.4f}")
plot_confusion_matrix(rf_metrics["confusion_matrix"], "Random Forest (imbalanced)")

print("\n--- Random Forest (balanced via undersampling) ---")
X_train_bal, y_train_bal = balance_undersample(X_train, y_train)
rf_bal = train_random_forest(X_train_bal, y_train_bal, n_estimators=100, max_depth=3)
rf_bal_metrics, rf_bal_pred = evaluate_model(rf_bal, X_test, y_test)
print(f"Precision: {rf_bal_metrics['precision']:.4f}")
print(f"Recall: {rf_bal_metrics['recall']:.4f}")
print(f"F1-Score: {rf_bal_metrics['f1_score']:.4f}")
print(f"ROC-AUC: {rf_bal_metrics['roc_auc']:.4f}")
plot_confusion_matrix(rf_bal_metrics["confusion_matrix"], "Random Forest (balanced)")
