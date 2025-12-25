import os, glob, time, sys
import numpy as np
import torch
from torch_geometric.datasets import QM9
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from utils import *

def preprocess(raw_dir: str = 'data/qm9/raw',
               smiles_file: str = 'data/qm9/smiles.npy',
               processed_dir: str = 'data/qm9/processed'):
    """
    Preprocesses data to make datasets easier
    
    Args:
        raw_dir (str): Directory to raw qm9 dataset. QM9 dataset will be downloaded automatically.
        smiles_file (str): Output file of smiles string table.
        processed_dir (str): Output directory of preprocessed data files.
    """
    t1 = time.perf_counter()               
    

    data = {}
    y_names = ['dipole', 'polarizability', 'homo', 'lumo', 'gap', 'ese', 
               'zpve', 'energy_0', 'energy', 'enthalpy', 'free_energy', 
               'heat_cap', 'atom_energy_0', 'atom_energy', 'atom_enthalpy', 
               'atom_free_energy', 'rot_c', 'rot_b', 'rot_c']
    smiles = []
    for x in QM9(raw_dir):
        n = x.pos.shape[0]
        if n not in data: data[n] = {k:[] for k in ['coord', 'numbers', 'smiles', 'morgan'] + y_names}
        data[n]['coord'].append(x.pos)
        data[n]['numbers'].append(x.z)
        morgan = cloud2fingerprint(x.pos, x.z)[1]
        bit_weights = 1 << np.arange(63, -1, -1, dtype=np.int64)
        morgan =  torch.from_numpy(morgan.reshape(-1, 8, 64) @ bit_weights)
        data[n]['morgan'].append(morgan)
        for i, name in enumerate(y_names):
            data[n][name].append(x.y[0,i])
        smi = smiles2cansmiles(x.smiles)
        data[n]['smiles'].append(len(smiles))
        smiles.append(smi)

    np.save(smiles_file, np.array(smiles))
    maccs = smiles2maccs(smiles)

    E = np.concatenate([g['energy'] for g in data.values()])
    H = np.concatenate([g['enthalpy'] for g in data.values()])
    G = np.concatenate([g['free_energy'] for g in data.values()])
    I = np.bincount(np.hstack([np.array(g['numbers']).flatten() for g in data.values()]))
    indices = np.nonzero(I)[0]
    I[indices] = np.arange(len(indices))
    eye = np.eye(len(indices), dtype=np.int8)
    F = np.concatenate([eye[I[g['numbers']]].sum(-2) for g in data.values()])
    shift_E = np.zeros(len(I), dtype=np.float32)
    shift_E[indices] = np.linalg.lstsq(F, E, rcond=None)[0]
    shift_H = np.zeros(len(I), dtype=np.float32)
    shift_H[indices] = np.linalg.lstsq(F, H, rcond=None)[0]
    shift_G = np.zeros(len(I), dtype=np.float32)
    shift_G[indices] = np.linalg.lstsq(F, G, rcond=None)[0]

    os.makedirs(processed_dir, exist_ok=True)
    for n in data.keys():
        d = {k: torch.from_numpy(np.array(x)) for k, x in data[n].items()}
        d['energy_rel'] = d['energy'] - shift_E[d['numbers'].int()].sum(1)
        d['enthalpy_rel'] = d['enthalpy'] - shift_H[d['numbers'].int()].sum(1)
        d['free_energy_rel'] = d['free_energy'] - shift_G[d['numbers'].int()].sum(1)
        d['maccs'] = maccs[d['smiles']]
        torch.save(d, os.path.join(processed_dir, f'{n:03}.pt'))
        print(f"Saved {n:03}.pt")

    t2 = time.perf_counter()
    print(f'Preprocessing completed in {t2-t1:.2f} seconds')

if __name__ == '__main__':
    preprocess(raw_dir = 'data/qm9/raw',
               smiles_file = 'data/qm9/smiles.npy',
               processed_dir = 'data/qm9/processed')
