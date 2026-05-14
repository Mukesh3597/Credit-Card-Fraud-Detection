from scr.data_preprocessing import load_data, clean_data
from scr.feature_engineering import create_features
import joblib


def main():

    # Load Data
    df = load_data("data/fraudTest.csv")

    df = clean_data(df)

    df = create_features(df)

    print("Data Ready Successfully!")
    print(df.head())
    model = joblib.load("models/model.pkl")

    X = df.drop("is_fraud", axis=1)

    predictions = model.predict(X)

    print("\nPredictions:")
    print(predictions[:10])


if __name__ == "__main__":
    main()