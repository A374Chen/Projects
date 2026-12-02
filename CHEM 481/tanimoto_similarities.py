#!/usr/bin/env python3

import time
import random
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from rdkit import Chem
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from rdkit.Chem import Draw
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import SimilarityMaps


#Read input file

ligands_df = pd.read_csv(
    "delaney-processed.csv"
)

#create molecules and store in array

molecules = []
valid_indices = []

for index, smiles in ligands_df["smiles"].items():

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is not None:

        molecules.append(mol)
        valid_indices.append(index)

    else:

        print("Invalid SMILES:", index, smiles)


print("Number of valid molecules:", len(molecules))


#Create molecular fingerprints 

rdkit_gen = rdFingerprintGenerator.GetRDKitFPGenerator(
    maxPath=7
)

fgrps = [
    rdkit_gen.GetFingerprint(mol)
    for mol in molecules
]


#Calculate number of fingerprints 

nfgrps = len(fgrps)

print("Number of fingerprints:", nfgrps)


#Calculate pairwise tanimoto similarities

def pairwise_similarity(fingerprints_list):

    n = len(fingerprints_list)

    similarities = np.zeros(
        (n, n),
        dtype=np.float32
    )

    for i in range(1, n):

        similarity = DataStructs.BulkTanimotoSimilarity(
            fingerprints_list[i],
            fingerprints_list[:i]
        )

        similarities[i, :i] = similarity
        similarities[:i, i] = similarity

    # Similarity of a molecule with itself
    np.fill_diagonal(similarities, 1.0)

    return similarities


start_time = time.time()

similarities = pairwise_similarity(fgrps)

end_time = time.time()

print("Similarity calculation completed.")
print("Time taken:", end_time - start_time, "seconds")


#Save matrix

np.savetxt(
    "similarities.txt",
    similarities,
    fmt="%.4f"
)

# Also save as CSV for easier Excel access
similarities_df = pd.DataFrame(
    similarities,
    index=valid_indices,
    columns=valid_indices
)

similarities_df.to_csv("similarities.csv")


#Visualize similarities and plot heatmap (both full and lower triangular) 

# Number of molecules to display
n_plot = min(15, nfgrps)

# Dynamic labels
labels = [
    f"lig{i+1}"
    for i in range(n_plot)
]

def normal_heatmap(sim):

    plt.figure(figsize=(12, 10))

    plot = sns.heatmap(
        sim[:n_plot, :n_plot],
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 6},
        cmap="viridis",
        vmin=0,
        vmax=1,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        cbar_kws={"shrink": 0.7}
    )

    plt.title(
        "Heatmap of Tanimoto Similarities",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        "tanimoto_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()


def lower_tri_heatmap(sim):

    # Select the first n_plot molecules
    sim_subset = sim[:n_plot, :n_plot]

    # Mask the upper triangle
    mask = np.triu(
        np.ones_like(sim_subset, dtype=bool),
        k=1
    )

    plt.figure(figsize=(12, 10))

    lower_tri_plot = sns.heatmap(
        sim_subset,
        mask=mask,
        annot=False,
        cmap="viridis",
        vmin=0,
        vmax=1,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        cbar_kws={"shrink": 0.7}
    )

    plt.title(
        "Lower Triangular Tanimoto Similarity Heatmap",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        "tanimoto_heatmap_lower_tri.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()


normal_heatmap(similarities)

lower_tri_heatmap(similarities)
