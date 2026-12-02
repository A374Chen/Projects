#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 00:12:51 2026

@author: angelinachen
"""


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator


#Read the files

df1 = pd.read_csv(
    "combined_solubility_dataset.csv",
    encoding="utf-8-sig"
)

df2 = pd.read_csv(
    "molecular_dataset_cleaned.csv",
    encoding="utf-8-sig"
)


# Remove hidden spaces from column names
df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()


#extract smiles and create molecules 

molecules1 = []
molecules2 = []

smiles1 = []
smiles2 = []

for smiles in df1["SMILES"]:

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is not None:
        molecules1.append(mol)
        smiles1.append(smiles)


for smiles in df2["SMILES_Solute"]:

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is not None:
        molecules2.append(mol)
        smiles2.append(smiles)


print("Dataset A:", len(molecules1))
print("Dataset B:", len(molecules2))


#Generate molecular "fingerprints" 

rdkit_gen = rdFingerprintGenerator.GetRDKitFPGenerator(
    maxPath=7
)

fingerprints1 = [
    rdkit_gen.GetFingerprint(mol)
    for mol in molecules1
]

fingerprints2 = [
    rdkit_gen.GetFingerprint(mol)
    for mol in molecules2
]


#Calculate cross-similarity 

similarities = np.zeros(
    (len(fingerprints1), len(fingerprints2)),
    dtype=np.float32
)

for i in range(len(fingerprints1)):

    similarity = DataStructs.BulkTanimotoSimilarity(
        fingerprints1[i],
        fingerprints2
    )

    similarities[i, :] = similarity


print("Similarity matrix shape:", similarities.shape)


#Save results

similarity_df = pd.DataFrame(
    similarities,
    index=smiles1,
    columns=smiles2
)

similarity_df.to_csv(
    "cross_similarity.csv"
)


#Visualize subset in a heatmap

n1 = min(15, len(fingerprints1))
n2 = min(15, len(fingerprints2))

plt.figure(figsize=(12, 10))

sns.heatmap(
    similarities[:n1, :n2],
    annot=True,
    fmt=".2f",
    cmap="viridis",
    vmin=0,
    vmax=1
)

plt.xlabel("Dataset B")
plt.ylabel("Dataset A")

plt.title("Cross-Dataset Tanimoto Similarity")

plt.tight_layout()

plt.savefig(
    "cross_similarity_heatmap.png",
    dpi=300
)

plt.show()
