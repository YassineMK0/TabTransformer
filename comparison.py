import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ===============================
# 1. Load predictions
# ===============================
xgb_df = pd.read_csv("xgboost_preds.csv")
tt_df = pd.read_csv("tabtransformer_preds.csv")

# Make sure the true labels match
y_true = xgb_df["true"].values

# ===============================
# 2. Compute metrics for XGBoost
# ===============================
xgb_preds = xgb_df["preds"].values
xgb_probs = xgb_df["probs"].values

xgb_acc = accuracy_score(y_true, xgb_preds)
xgb_f1 = f1_score(y_true, xgb_preds)
xgb_roc = roc_auc_score(y_true, xgb_probs)

# ===============================
# 3. Compute metrics for TabTransformer
# ===============================
tt_preds = tt_df["preds"].values
tt_probs = tt_df["probs"].values

tt_acc = accuracy_score(y_true, tt_preds)
tt_f1 = f1_score(y_true, tt_preds)
tt_roc = roc_auc_score(y_true, tt_probs)

# ===============================
# 4. Comparison table
# ===============================
comparison = pd.DataFrame({
    "Model": ["XGBoost", "TabTransformer"],
    "Accuracy": [xgb_acc, tt_acc],
    "F1-score": [xgb_f1, tt_f1],
    "ROC-AUC": [xgb_roc, tt_roc]
})

print("\n===== Model Comparison =====")
print(comparison)
