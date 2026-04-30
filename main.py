import os
from data_loader import load_data, describe
from cleaning import clean
from eda import run_eda
from model import train_and_evaluate

os.makedirs("outputs", exist_ok=True)

print("=" * 50)
print("STEP 1: Load data")
print("=" * 50)
df_raw = load_data()
describe(df_raw)

print("\n" + "=" * 50)
print("STEP 2: Clean data")
print("=" * 50)
df_clean = clean(df_raw)

print("\n" + "=" * 50)
print("STEP 3: EDA & Visualisations")
print("=" * 50)
run_eda(df_clean)

print("\n" + "=" * 50)
print("STEP 4: Feature Engineering & Modelling")
print("=" * 50)
train_and_evaluate(df_clean)

print("\nDone. All outputs saved in ./outputs/")