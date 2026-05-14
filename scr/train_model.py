from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

from data_preprocessing import load_data, clean_data
from feature_engineering import create_features

# Load Data
df = load_data("data/fraudTest.csv")

# Clean Data
df = clean_data(df)

# Feature Engineering
df = create_features(df)
df = df.sample(50000, random_state=42)

# Features and Target
X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, "models/model.pkl")

print("\nModel Saved Successfully!")
print("Name : Mukesh")
print("Roll No : BCA25124044")
