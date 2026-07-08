import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv("Data Set For Task-20260511T123435Z-3-001/Data Set For Task/1) iris.csv")
print("\nMissing Values:")
print(df.isnull().sum())


duplicates = df.duplicated().sum()
print(f"\nDuplicate Rows: {duplicates}")

# Remove duplicates if they exist
df = df.drop_duplicates()

encoder = LabelEncoder()
df["species"] = encoder.fit_transform(df["species"])
print("\nEncoded Species:")
print(df.head())

scaler = StandardScaler()

features = ["sepal_length", "sepal_width",
            "petal_length", "petal_width"]

df[features] = scaler.fit_transform(df[features])

print("\nScaled Dataset:")
print(df.head())

X = df.drop("species", axis=1)
y = df["species"]

print("\nStatistical Summary:")

print(df.describe())

print("\nFeatures:")
print(X.head())
