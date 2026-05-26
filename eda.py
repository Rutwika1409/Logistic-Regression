import pandas as pd
import os

df = pd.read_csv("data/diabetes.csv")

cols = [
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI'
]

for col in cols:
    df[col] = df[col].replace(0, df[col].median())

os.makedirs("data", exist_ok=True)

df.to_csv("data/cleaned_diabetes.csv", index=False)

print("Cleaned dataset saved successfully")