import pandas as pd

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
