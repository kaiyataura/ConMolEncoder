import numpy as np
import torch
import os
import rdkit
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

def save_smiles_targets(smiles, targets, save_dir):
    assert smiles.shape[0] == targets.shape[0] and len(targets.shape) <= 2
    molecules = {}
    skipped = 0
    kept = 0
    for smile, target in tqdm(zip(smiles, targets)):
        try:
            mol = Chem.MolFromSmiles(smile)
            mol = Chem.AddHs(mol)
            if mol.GetNumAtoms() > 150: raise TooLarge(f"molecule had {mol.GetNumAtoms()}, will take too long")
            AllChem.EmbedMolecule(mol)
            numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()] # 1D list
            conf = mol.GetConformer()
            coord = [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())] # [n, 3] list
            num_atoms = len(numbers)
            if num_atoms not in molecules: molecules[num_atoms] = {"coord": [], "numbers": [], "target": []}
            molecules[num_atoms]["coord"].append(torch.tensor(coord))
            molecules[num_atoms]["numbers"].append(torch.tensor(numbers))
            molecules[num_atoms]["target"].append(target)
            kept += 1
        except:
            skipped += 1
            print(f"smiles: {smile} didnt parse properly, removing from dataset")
    print(f"skipped a total of {skipped} points, kept {kept} points")
    # print(molecules)
    for num_atoms in molecules:
        molecules[num_atoms] = {k: torch.stack(v) for k, v in molecules[num_atoms].items()}
        molecules[num_atoms]["target"] = molecules[num_atoms]["target"].unsqueeze(1)
        torch.save(molecules[num_atoms], f"{save_dir}/{str(num_atoms).zfill(3)}.pt")

# # BBBP:
# data_dir = "probe_datasets/BBBP.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/BBBP"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, 2]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, 3]
# save_smiles_targets(smiles, targets, save_dir)
    
# # tox21:
# data_dir = "probe_datasets/tox21.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/tox21"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, 0:12]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, 13]
# save_smiles_targets(smiles, targets, save_dir)

# # toxcast
# data_dir = "probe_datasets/toxcast.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/toxcast"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, 1:]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, 0]
# save_smiles_targets(smiles, targets, save_dir)

# # sider
# data_dir = "probe_datasets/sider.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/sider"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, 1:]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, 0]
# save_smiles_targets(smiles, targets, save_dir)

# # clintox
# data_dir = "probe_datasets/clintox.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/clintox"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, 1:]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, 0]
# save_smiles_targets(smiles, targets, save_dir)

# # muv
# data_dir = "probe_datasets/muv.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/muv"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, :-2]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, -1]
# filter_empty = smiles != ""
# smiles = smiles[filter_empty]
# targets = targets[filter_empty]
# save_smiles_targets(smiles, targets, save_dir)

# # bace
# data_dir = "probe_datasets/bace.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/bace"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, 2]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, 0]
# save_smiles_targets(smiles, targets, save_dir)

# # HIV
# data_dir = "probe_datasets/HIV.csv"
# save_dir = "/storage/users/sheng_shu/grapheval_data/probe_datasets/HIV"
# df = pd.read_csv(data_dir, sep=',', header=None).values
# targets = df[1:, 2]
# targets = torch.tensor(targets.astype(float))
# smiles = df[1:, 0]
# filter_empty = smiles != ""
# smiles = smiles[filter_empty]
# targets = targets[filter_empty]
# save_smiles_targets(smiles, targets, save_dir)