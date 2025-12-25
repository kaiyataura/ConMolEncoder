import h5py, os, sys, time
import numpy as np
import torch
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from utils import *

def preprocess(raw_file: str = 'data/aimnet/raw/aimnet2_wb97m.h5',
               energy_shift_file: str = 'data/aimnet/energy_shift.npy',
               smiles_file: str = 'data/aimnet/smiles.npy',
               processed_dir: str = 'data/aimnet/processed'):
    """`
    Preprocesses data to make datasets easier
    
    Args:
        raw_file (str): Path to raw aimnet .h5 data file.
        energy_shift_file (str): Path to energy shift .npy file.
        smiles_file (str): Output file of smiles string table.
        processed_dir (str): Output directory of preprocessed data files.
    """
    t1 = time.perf_counter()

    raw = h5py.File(raw_file, 'r')
    energy_shift = torch.from_numpy(np.load(energy_shift_file))

    os.makedirs(processed_dir, exist_ok=True)

    unique_smiles = np.empty(0, dtype=str)
    for d in raw.values():
        data = {k: torch.from_numpy(np.array(d[k])) for k in d.keys()}
        print(f"Processing molecules of size {data['coord'].shape[1]}")
        data['energy'] = data['energy'].to(torch.float32)
        data['energy_rel'] = data['energy'] - energy_shift[data['numbers'].int()].sum(1)
        # data["morgan"] = clouds2fingerprints(data['coord'], data['numbers'], data['charges'], len(data['coord']) > 20000)
        # data['maccs'], data['e3fp'], smiles = clouds2info(data['coord'], data['numbers'], mp=False)
        data["morgan"], smiles = clouds2info(data['coord'], data['numbers'], mp=True)
        unique, index = np.unique(smiles, return_inverse=True)
        data['smiles'] = torch.from_numpy(index + len(unique_smiles))
        unique_smiles = np.concatenate([unique_smiles, unique])

        torch.save(data, os.path.join(processed_dir, f'{data['coord'].shape[1]:03}.pt'))
        print(f"Saved {data['coord'].shape[1]:03}.pt")
    raw.close()
    np.save(smiles_file, unique_smiles)

    t2 = time.perf_counter()
    print(f'Preprocessing completed in {t2-t1:.2f} seconds')

def calc_energy_shift(data_file: str, return_dict=False):
    data = h5py.File(data_file, 'r')
    E = np.concatenate([g['energy'] for g in data.values() if len(g)])
    I = np.bincount(np.hstack([np.array(g['numbers']).flatten() for g in data.values()]))
    indices = np.nonzero(I)[0]
    I[indices] = np.arange(len(indices))
    eye = np.eye(len(indices), dtype=np.int8)
    F = np.concatenate([eye[I[g['numbers']]].sum(-2) for g in data.values()])
    sap = np.linalg.lstsq(F, E, rcond=None)[0]

    if return_dict: return dict(zip(indices, sap))
    res = np.zeros(len(I), dtype=np.float32)
    res[indices] = sap
    data.close()
    return res

if __name__ == '__main__':

    # preprocess(raw_file='data/aimnet/raw/aimnet2_wb97m.h5',
    #            energy_shift_file='data/aimnet/energy_shift.npy',
    #            smiles_file='data/aimnet/test.npy',
    #            processed_dir = 'data/aimnet/test')
    preprocess(raw_file = '/storage/users/sheng_shu/encoder_data/aimnet/raw/aimnet2_wb97m.h5',
               energy_shift_file = '/storage/users/sheng_shu/encoder_data/aimnet/energy_shift.npy',
               smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/morgan_smiles.npy',
               processed_dir = '/storage/users/sheng_shu/encoder_data/aimnet/morgan_fingerprints')