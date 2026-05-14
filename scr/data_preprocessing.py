import pandas as pd


def load_data(file_path="data/raw/fraudTest.csv"):
    df = pd.read_csv(file_path)
    return df


def clean_data(df):
    drop_cl = ["first", "last", "street", "cc_num", "trans_num"]
    df = df.drop(columns=drop_cl, errors="ignore")


    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"], errors="coerce"
    )
    df["dob"] = pd.to_datetime(df["dob"], errors="coerce")
    print("After conversion dtype:", df["trans_date_trans_time"].dtype)

    return df


if __name__ == "__main__":
    df = load_data()  
    df = clean_data(df) 
    print(df.head())
