"""Why cleaning is necessary

Missing values appear as "?"

Income labels contain trailing "."

Transformers are sensitive to noise"""
import pandas as pd
import numpy as np
columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income"
]

train_df = pd.read_csv(
    "data/adult.data.txt",
    names=columns,
    sep=", ",
    engine="python"
)

test_df = pd.read_csv(
    "data/adult.test.txt",
    names=columns,
    sep=", ",
    engine="python",
    skiprows=1
)

df = pd.concat([train_df, test_df], ignore_index=True)

# Replace missing values
df.replace("?", np.nan, inplace=True)

# Drop rows with missing values (standard practice for this dataset)
df.dropna(inplace=True)

# Fix target label
df["income"] = df["income"].str.replace(".", "", regex=False)
df["income"] = (df["income"] == ">50K").astype(int)
"""Feature separation (core TabTransformer step)"""
categorical_cols = [
    "workclass", "education", "marital_status",
    "occupation", "relationship", "race", "sex", "native_country"
]

numerical_cols = [
    "age", "fnlwgt", "education_num",
    "capital_gain", "capital_loss", "hours_per_week"
]
"""Encoding categorical features (integer encoding)"""
from sklearn.preprocessing import LabelEncoder

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
"""Normalizing numerical features"""
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
"""Preparing data for PyTorch"""
import torch
from sklearn.model_selection import train_test_split

X_cat = torch.tensor(df[categorical_cols].values, dtype=torch.long)
X_num = torch.tensor(df[numerical_cols].values, dtype=torch.float)
y = torch.tensor(df["income"].values, dtype=torch.float)

X_cat_train, X_cat_val, X_num_train, X_num_val, y_train, y_val = train_test_split(
    X_cat, X_num, y, test_size=0.2, stratify=y, random_state=42
)
# Save cleaned dataset
df.to_csv("data/adult_clean.csv", index=False)

print("✅ Clean dataset saved as data/adult_clean.csv")
print("Final shape:", df.shape)

