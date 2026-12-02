#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 15:03:40 2026

@author: angelinachen
"""

# ================================================
# Angelina Chen
# CHEM 481 project
# University of Waterloo, Department of Chemistry
# ================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import joblib

from rdkit import Chem
from rdkit.Chem import Descriptors

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


#Loading dataset
data = pd.read_csv("combined_solubility_dataset.csv")

# Clean column names
data.columns = data.columns.str.strip()

print("Dataset columns:")
print(data.columns.tolist())

print("\nDataset preview:")
print(data.head())


#Cleaning data

smiles_column = "SMILES" #Change to match column heading  for SMILES input
#LogS_column = "measured log solubility in mols per litre" #for Delaney
LogS_column = "LogS" #for main combined file

# Convert LogS and temperature to numeric
data[LogS_column] = pd.to_numeric(
    data[LogS_column], errors="coerce"
)

# data["T"] = pd.to_numeric(
#     data["T"], errors="coerce"
# )

# Remove missing SMILES and LogS values
data = data.dropna(
    subset=[smiles_column, LogS_column]
)

data = data.reset_index(drop=True)


#Calculating molecular descriptors

def calculate_descriptors(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    descriptors = {

        "MolWt": Descriptors.MolWt(mol),

        "LogP": Descriptors.MolLogP(mol),

        "TPSA": Descriptors.TPSA(mol),

        "HBD": Descriptors.NumHDonors(mol),

        "HBA": Descriptors.NumHAcceptors(mol),

        "RotatableBonds": Descriptors.NumRotatableBonds(mol),

        "AromaticRings": Descriptors.NumAromaticRings(mol),

        "HeavyAtoms": Descriptors.HeavyAtomCount(mol),

        "RingCount": Descriptors.RingCount(mol),

        "FractionCSP3": Descriptors.FractionCSP3(mol),

        "MolMR": Descriptors.MolMR(mol)
    }

    return descriptors


# Generate descriptors for all molecules

features = data[smiles_column].apply(
    calculate_descriptors
)

# Remove invalid molecular structures

valid = features.notna()

data = data.loc[valid].reset_index(drop=True)

features = features[valid]

X = pd.DataFrame(
    features.tolist()
)

y = data[LogS_column].astype(float)


#Train/test split

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42
)


#Train model (random forest) 

model = RandomForestRegressor(

    n_estimators= 300, #100,#300

    max_depth=None, #20, #None 

    min_samples_split=2,

    min_samples_leaf=1,#2, #1 

    random_state=42,

    n_jobs=1,#2 #1 
)

model.fit(X_train, y_train)


#Eval model

predictions = model.predict(X_test)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

mae = mean_absolute_error(
    y_test, predictions
)

r2 = r2_score(
    y_test, predictions
)

pearson_r, p_value = stats.pearsonr(
    y_test, predictions
)

print("MODEL PERFORMANCE")

print("Number of molecules:", len(data))

print("Number of descriptors:", X.shape[1])

print("RMSE:", round(rmse, 4))

print("MAE:", round(mae, 4))

print("R2:", round(r2, 4))

print("Pearson correlation:", round(pearson_r, 4))

print("P-value:", p_value)


#Plot expt vs predicted solubility

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.65
)

# Perfect prediction reference line

minimum = min(y_test.min(), predictions.min())

maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Experimental LogS")

plt.ylabel("Predicted LogS")

plt.title("Experimental vs Predicted Molecular Solubility")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()



# save model

joblib.dump(

    {
        "model": model,
        "features": list(X.columns),
        "uses_temperature": "Temperature" in X.columns
    },

    "solubility_model.pkl"
)

print("\nModel saved as solubility_model.pkl")

#Compare with other models: 
#Create a new dataset with the WaS data, run and plot with their parameters and compare 


#Take molecules, run unknown and plot with known 

#Test how similar the datasets are with each other (tanimoto similarities)


# predicting solubility of new molecules

def predict_solubility(smiles, temperature=None):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:

        print("Invalid SMILES string.")

        return None

    descriptors = calculate_descriptors(smiles)

    if "Temperature" in X.columns:

        if temperature is None:

            print("Please provide a temperature.")

            return None

        descriptors["Temperature"] = temperature

    molecule_features = pd.DataFrame(

        [descriptors],

        columns=X.columns

    )

    prediction = model.predict(
        molecule_features
    )[0]

    # print("\nMolecule:", smiles)

    # print("Predicted LogS:", round(prediction, 4))

    # print(
    #     "Predicted molar solubility:",
    #     f"{10**prediction:.6g} mol/L"
    # )

    return prediction


#Testing with an actual function that plots

#Extract smiles
#Run through loop 
#Plot against experimental values 



def solubility_test(input_file):

    # Load testing dataset
    test_data = pd.read_csv(input_file)

    smiles_column = "SMILES_Solute"
    LogS_column = "LogS(g/100g)"

    # Clean data
    test_data.columns = test_data.columns.str.strip()

    test_data[LogS_column] = pd.to_numeric(
        test_data[LogS_column],
        errors="coerce"
    )

    test_data = test_data.dropna(
        subset=[smiles_column, LogS_column]
    ).reset_index(drop=True)

    # Store predictions
    predictions = []

    experimental_values = []

    valid_smiles = []

    # Predict each molecule
    for smiles, experimental in zip(
        test_data[smiles_column],
        test_data[LogS_column]
    ):

        prediction = predict_solubility(smiles)

        if prediction is not None:

            predictions.append(prediction)

            experimental_values.append(experimental)

            valid_smiles.append(smiles)

    # Create results dataframe
    results = pd.DataFrame({

        "SMILES": valid_smiles,

        "Predicted_LogS": predictions,

        "Experimental_LogS": experimental_values

    })

    print("\nPrediction results:")
    print(results.head())

    # Plot predictions
    plt.figure(figsize=(8, 6)) 

    plt.scatter(
        predictions,
        experimental_values,
        alpha=0.6
    )

    plt.xlabel("Predicted LogS")

    plt.ylabel("Experimental LogS")

    plt.title("MixtureSolDB: Predicted vs Experimental")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.show()
    
    r2 = r2_score(
        experimental_values, predictions
    )
    
    print("R2:", round(r2, 4))

    rmse = np.sqrt(
        mean_squared_error(experimental_values, predictions)
    )

    mae = mean_absolute_error(
        experimental_values, predictions
    )

    pearson_r, p_value = stats.pearsonr(
        experimental_values, predictions
    )
  
    print("TESTING PERFORMANCE")

    print("Number of molecules:", len(data))


    print("RMSE:", round(rmse, 4))

    print("MAE:", round(mae, 4))

    print("R2:", round(r2, 4))

    print("Pearson correlation:", round(pearson_r, 4))

    print("P-value:", p_value)

    return results


# Run testing

        
    
solubility_test("molecular_dataset_cleaned.csv")
# predict_solubility(
#     "CCO",
#     temperature=298.15
# )



