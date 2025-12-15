import pandas as pd

df = pd.read_csv("data/adult_clean.csv")
categorical_cols = [
    "workclass", "education", "marital_status",
    "occupation", "relationship", "race", "sex", "native_country"
]

numerical_cols = [
    "age", "fnlwgt", "education_num",
    "capital_gain", "capital_loss", "hours_per_week"
]

target = "income"
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

X = df[categorical_cols + numerical_cols]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numerical_cols)
    ]
)
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

xgb_pipeline = Pipeline([
    ("prep", preprocessor),
    ("model", xgb_model)
])

xgb_pipeline.fit(X_train, y_train)

xgb_preds = xgb_pipeline.predict(X_test)
xgb_probs = xgb_pipeline.predict_proba(X_test)[:, 1]

print("XGBoost Accuracy:", accuracy_score(y_test, xgb_preds))
print("XGBoost F1:", f1_score(y_test, xgb_preds))
print("XGBoost ROC-AUC:", roc_auc_score(y_test, xgb_probs))
xgb_pred_df = pd.DataFrame({
    "true": y_test.values,
    "preds": xgb_preds,
    "probs": xgb_probs
})

xgb_pred_df.to_csv("xgboost_preds.csv", index=False)
print("\nPredictions saved to xgboost_preds.csv")