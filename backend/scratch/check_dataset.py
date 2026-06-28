import pandas as pd
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
dataset_csv = os.path.normpath(os.path.join(_HERE, "..", "..", "dataset", "disease_prediction", "dataset.csv"))

df = pd.read_csv(dataset_csv)

print("\nExample symptoms for Heart attack:")
heart_rows = df[df["Disease"].str.lower() == "heart attack"].head(3)
for idx, row in heart_rows.iterrows():
    symptoms = [str(val).strip() for col, val in row.items() if col != "Disease" and pd.notna(val)]
    print(f"Row {idx}: {symptoms}")
