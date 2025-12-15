# ===============================
# 1. Imports
# ===============================
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ===============================
# 2. Load cleaned dataset
# ===============================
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

# ===============================
# 3. Encode categorical features
# ===============================
df_tt = df.copy()
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_tt[col] = le.fit_transform(df_tt[col])
    encoders[col] = le

# ===============================
# 4. Normalize numerical features
# ===============================
scaler = StandardScaler()
df_tt[numerical_cols] = scaler.fit_transform(df_tt[numerical_cols])

# ===============================
# 5. Convert to PyTorch tensors
# ===============================
X_cat = torch.tensor(df_tt[categorical_cols].values, dtype=torch.long)
X_num = torch.tensor(df_tt[numerical_cols].values, dtype=torch.float)
y = torch.tensor(df_tt[target].values, dtype=torch.float)

X_cat_train, X_cat_test, X_num_train, X_num_test, y_train, y_test = train_test_split(
    X_cat, X_num, y, test_size=0.2, stratify=y, random_state=42
)

# ===============================
# 6. TabTransformer model
# ===============================
class TabTransformer(nn.Module):
    def __init__(self, cat_dims, num_dim, embed_dim=32, n_heads=4, depth=2):
        super().__init__()

        self.embeddings = nn.ModuleList([
            nn.Embedding(cat_dim, embed_dim) for cat_dim in cat_dims
        ])

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=depth
        )

        self.classifier = nn.Sequential(
            nn.Linear(len(cat_dims) * embed_dim + num_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x_cat, x_num):
        x = torch.stack(
            [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)],
            dim=1
        )
        x = self.transformer(x)
        x = x.flatten(start_dim=1)
        x = torch.cat([x, x_num], dim=1)
        return self.classifier(x)

# ===============================
# 7. Create model
# ===============================
cat_dims = [df_tt[col].nunique() for col in categorical_cols]
num_dim = len(numerical_cols)

model = TabTransformer(
    cat_dims=cat_dims,
    num_dim=num_dim,
    embed_dim=32,
    n_heads=4,
    depth=2
)

# ===============================
# 8. Training
# ===============================
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.BCEWithLogitsLoss()

model.train()
epochs = 10

for epoch in range(epochs):
    optimizer.zero_grad()
    logits = model(X_cat_train, X_num_train).squeeze()
    loss = criterion(logits, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch [{epoch+1}/{epochs}] | Loss: {loss.item():.4f}")

# ===============================
# 9. Evaluation
# ===============================
model.eval()
with torch.no_grad():
    logits = model(X_cat_test, X_num_test).squeeze()
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).int()

print("\n===== TabTransformer Results =====")
print("Accuracy :", accuracy_score(y_test, preds))
print("F1-score :", f1_score(y_test, preds))
print("ROC-AUC  :", roc_auc_score(y_test, probs))
pred_df = pd.DataFrame({
    "true": y_test.numpy(),
    "preds": preds.numpy(),
    "probs": probs.numpy()
})

pred_df.to_csv("tabtransformer_preds.csv", index=False)
print("\nPredictions saved to tabtransformer_preds.csv")