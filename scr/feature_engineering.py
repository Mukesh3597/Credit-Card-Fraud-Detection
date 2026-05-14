import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def create_features(df):

    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day"] = df["trans_date_trans_time"].dt.day
    df["month"] = df["trans_date_trans_time"].dt.month

  
    df["age"] = (
        df["trans_date_trans_time"].dt.year
        - df["dob"].dt.year
    )

   
    df["distance"] = np.sqrt(
        (df["lat"] - df["merch_lat"]) ** 2
        + (df["long"] - df["merch_long"]) ** 2
    )

    df["high_amt"] = (df["amt"] > df["amt"].mean()).astype(int)

   
    cat_cols = [
        "merchant",
        "category",
        "gender",
        "city",
        "state",
        "job"
    ]

    le = LabelEncoder()

    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    df = df.drop(
        columns=[
            "trans_date_trans_time",
            "dob"
        ],
        errors="ignore"
    )

    return df
