import pandas as pd

df = pd.read_csv("gaia_rrlyrae.csv")

print("Number of rows:", len(df))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five stars:")
print(df.head().to_string())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate Gaia IDs:")
print(df["source_id"].duplicated().sum())