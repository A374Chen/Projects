#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 15:27:25 2026

@author: angelinachen
"""


import pandas as pd
import numpy as np

# List datasets
files = [
    "acetone_solubility_data.csv",
    "benzene_solubility_data.csv",
    "ethanol_solubility_data.csv",
    "water_solubility_data.csv",
    "Gihan_SMILES_Cleaned.xlsx",
    # "Huuskonen_2000_Table4.csv",
    # "curated-solubility-dataset.csv"
]


# defining datasets and their names

column_mapping = {

    "acetone_solubility_data.csv": {
        "smiles": "SMILES",
        "logs": "LogS"
    },

    "benzene_solubility_data.csv": {
        "smiles": "SMILES",
        "logs": "LogS"
    },

    "ethanol_solubility_data.csv": {
        "smiles": "Canonical_SMILES",
        "logs": "Solubility"
    },

    "water_solubility_data.csv": {
        "smiles": "Canonical_SMILES",
        "logs": "Solubility"
    },

    "Gihan_SMILES_Cleaned.xlsx": {
        "smiles": "Canonical_SMILES",
        "logs": "Solubility"
    }#,

    # "Huuskonen_2000_Table4.csv": {
    #     "smiles": "Compound",
    #     "logs": "logS_observed"
    # },

    # "curated-solubility-dataset.csv": {
    #     "smiles": "SMILES",
    #     "logs": "Solubility"
    # }
}



# loading and "standardizing" datasets


all_data = []

for file, mapping in column_mapping.items():

    print("\nLoading:", file)

    # Read CSV or Excel
    if file.endswith(".xlsx"):
        df = pd.read_excel(file)

    elif file.endswith(".csv"):
        df = pd.read_csv(file)

    else:
        print("Unsupported file format:", file)
        continue

    # Clean column names
    df.columns = df.columns.str.strip()

    print("Available columns:", df.columns.tolist())

    smiles_col = mapping["smiles"]
    logs_col = mapping["logs"]

    # Check whether required columns exist
    if smiles_col not in df.columns:

        print("Missing SMILES column:", smiles_col)
        continue

    if logs_col not in df.columns:

        print("Missing LogS column:", logs_col)
        continue

    # Standardize column names
    df = df.rename(columns={
        smiles_col: "SMILES",
        logs_col: "LogS"
    })

    # Keep relevant columns
    df = df[["SMILES", "LogS"]].copy()

    # Convert LogS to numerical values
    df["LogS"] = pd.to_numeric(
        df["LogS"], errors="coerce"
    )

    # Add dataset source
    df["Source"] = file

    # Remove missing values
    df = df.dropna(
        subset=["SMILES", "LogS"]
    )

    # Add to combined dataset
    all_data.append(df)

    print("Successfully loaded:", len(df), "rows")



# combine all datasets


data = pd.concat(
    all_data,
    ignore_index=True
)

print("\n================================")
print("COMBINED DATASET")
print("================================")

print("Total measurements:", len(data))

print("\nMeasurements per dataset:")
print(data["Source"].value_counts())

print("\nCombined dataset preview:")
print(data.head())



# Save the dataset 


data.to_csv(
    "combined_solubility_dataset_half.csv",
    index=False
)

print("\nCombined dataset saved successfully!")
