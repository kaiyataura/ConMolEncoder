import msgpack
import os
import numpy as np
import torch
from tqdm import tqdm
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from utils import *
import time
from collections import defaultdict
import gc

def consolidate(raw_dir = "/storage/users/sheng_shu/encoder_data/geom/geom_all"):
    dirs = os.listdir(raw_dir)
    paths_dict = dict()
    for d in dirs:
        if len(d) <= 6: continue
        key = d[0:3]
        if key not in paths_dict: paths_dict[key] = []
        paths_dict[key].append(d)

    for num_atoms in paths_dict:
        print(num_atoms)
        merged_dict = dict()
        L = paths_dict[num_atoms]
        for path in L:
            data = torch.load(f"{raw_dir}/{path}")
            for k in data:
                if k not in merged_dict: merged_dict[k] = []
                merged_dict[k].append(data[k])
        
        for k in merged_dict:
            # print(merged_dict[k])
            if k != "smiles": 
                merged_dict[k] = torch.cat(merged_dict[k]).squeeze(1)
            else:
                merged_dict[k] = torch.cat(merged_dict[k])
        torch.save(merged_dict, f"{raw_dir}/{num_atoms}.pt")

def preprocess(raw_dir: str = 'data/geom/raw',
               smiles_file: str = 'data/geom/smiles.npy',
               processed_dir: str = 'data/geom/processed'):
    t1 = time.perf_counter()
    
    os.makedirs(processed_dir, exist_ok=True)

    data = defaultdict(lambda: defaultdict(list))
    smiles = []
    
    drugs_file = os.path.join(raw_dir, "drugs_crude.msgpack")
    f = open(drugs_file, "rb")
    unpacker = msgpack.Unpacker(f)
    items = 0
    save_idx = 0
    for i, mol_data in enumerate(unpacker):
        print(items)
        for smi, mol_data in tqdm(mol_data.items(), desc=f'Processing data in index {i}'):
            smiles.append(smi)
            # generate morgan fingerprint from SMILEs, make it shape [1, fingerprint_size]
            fingerprint_bv = smiles2fingerprint(smi)
            bit_weights = 1 << np.arange(63, -1, -1, dtype=np.int64)
            fingerprint = torch.from_numpy(fingerprint_bv.reshape(-1, 8, 64) @ bit_weights).unsqueeze(0)

            num_atoms = len(mol_data["conformers"][0]["xyz"])
            
            for conformer in mol_data["conformers"]:
                info = np.array(conformer["xyz"])
                num_atoms = len(info)
                numbers = torch.from_numpy(info[:, 0].astype(int)).unsqueeze(0)
                x = torch.from_numpy(info[:, 1:]).unsqueeze(0)
                data[num_atoms]['coord'].append(x)
                data[num_atoms]['numbers'].append(numbers)
                data[num_atoms]['fingerprint'].append(fingerprint)
                data[num_atoms]['smiles'].append(len(smiles)-1)
                items += 1
        if items > 10000000:
            print("saving partial to clear space")
            for num_atoms, mol_data in tqdm(data.items(), f'Saving files'):
                mol_data = {k: torch.from_numpy(np.array(x)) for k, x in mol_data.items()}
                torch.save(mol_data, os.path.join(processed_dir, f'{num_atoms:03}_{save_idx}.pt'))
            data = defaultdict(lambda: defaultdict(list))
            gc.collect()
            save_idx += 1
            items = 0

    np.save(smiles_file, np.array(smiles))

    for num_atoms, mol_data in tqdm(data.items(), f'Saving files'):
        mol_data = {k: torch.from_numpy(np.array(x)) for k, x in mol_data.items()}
        torch.save(mol_data, os.path.join(processed_dir, f'{num_atoms:03}_{save_idx}.pt'))

    f.close()
    t2 = time.perf_counter()
    print(f'Preprocessing completed in {t2-t1:.2f} seconds')

    consolidate(processed_dir)

if __name__ == '__main__':
    # preprocess(raw_dir = 'data/geom/raw',
    #            smiles_file = 'data/geom/smi.npy',
    #            processed_dir = 'data/geom/processed')
    preprocess(raw_dir = '/storage/users/sheng_shu/encoder_data/geom',
               smiles_file = '/storage/users/sheng_shu/encoder_data/geom/smiles.npy',
            #    processed_dir = '/storage/users/sheng_shu/encoder_data/geom')
               processed_dir = '/storage/users/sheng_shu/encoder_data/geom/geom_all')

        
