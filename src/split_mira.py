
from pathlib import Path
import pandas as pd

INPUT_FILE = Path("new_data/ellipsoidal1k.csv")
OUTPUT_DIR = Path("new_data")

RANDOM_STATE = 42

df = pd.read_csv(INPUT_FILE, dtype={"source_id": "string"})

#remove duplicate source IDs
df = df.drop_duplicates(subset=["source_id"])

if len(df) != 1000:
    raise ValueError(
        f"Expected 1000 unique stars, but found {len(df)}."
    )

#randomly shuffle the stars
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

#split into training and testing datasets
training = df.iloc[:800].copy()
testing = df.iloc[800:].copy()

#save both files
training.to_csv(OUTPUT_DIR / "ellipsoidal.csv", index=False)
testing.to_csv(OUTPUT_DIR / "ellipsoidal_test_set.csv", index=False)

print(f"Training stars: {len(training)}")
print(f"Testing stars: {len(testing)}")

#verify there are no overlapping source IDs
overlap = set(training["source_id"]) & set(testing["source_id"])

print(f"Overlapping stars: {len(overlap)}")
print("Split completed successfully.")