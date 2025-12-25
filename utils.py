import numpy as np
import torch
from tqdm import tqdm
import ase.io, io
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from collections import Counter
import openbabel as ob
from openbabel import openbabel
from concurrent.futures import ProcessPoolExecutor
from dataset import *
# import pubchempy as pcp
# from e3fp.pipeline import *
# from e3fp.config.params import default_params
# from e3fp.fingerprint.fprinter import Fingerprinter
from rdkit.Chem import rdFingerprintGenerator

# Suppress all warnings because they are annoying
# import warnings
# warnings.filterwarnings("ignore")
# from rdkit import RDLogger
# RDLogger.DisableLog('rdApp.*')
# openbabel.obErrorLog.SetOutputLevel(0)
# import logging
# logging.disable(logging.INFO)

_obconvertcan = openbabel.OBConversion()
_obconvertcan.SetInAndOutFormats("xyz", "can")
_obconvertmol = openbabel.OBConversion()
_obconvertmol.SetInAndOutFormats("xyz", "mol")
_obconvertmol.SetOptions("s", openbabel.OBConversion.OUTOPTIONS)
# _fingerprinter = Fingerprinter(
#     bits = 1024,
#     level = 5,
#     radius_multiplier = 1.718,
#     stereo = True,
#     counts = False,
#     include_disconnected = True,
#     rdkit_invariants = False,
#     remove_duplicate_substructs = True,
#     exclude_floating = False,
# )

def smiles2count(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    atoms = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    return dict(Counter(atoms))

def cloud2obmol(coord, number):
    atoms = ase.Atoms(positions=coord, numbers=number)
    xyz_io = io.StringIO()
    ase.io.write(xyz_io, atoms, format='xyz')

    mol = openbabel.OBMol()
    _obconvertcan.ReadString(mol, xyz_io.getvalue())
    mol.ConnectTheDots()
    mol.PerceiveBondOrders()
    return mol

def cloud2smiles(coord, number):
    s = _obconvertcan.WriteString(cloud2obmol(coord, number))
    return s.strip()

def smiles2mol(smiles):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    mol = Chem.AddHs(mol)
    return mol

def obmol2mol(obmol, i):
    mol = _obconvertmol.WriteString(obmol)
    mol = Chem.MolFromMolBlock(mol, sanitize=False, removeHs=False, strictParsing=False)
    if mol is None: 
        print(i)
        print(_obconvertmol.WriteString(obmol))
        raise Exception('AAAAAAAAAAAA')
    Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    return mol

def cloud2mol(coord, number): return obmol2mol(cloud2obmol(coord, number))

def mol2maccs(mol):
    bv = MACCSkeys.GenMACCSKeys(mol)
    arr = np.array(bv.ToList(), dtype=np.int8)[1:] # index 0 is unused
    return arr

def cloud2maccs(coord, number): return mol2maccs(cloud2mol(coord, number))

def mol2e3fp(mol, return_idx=False): 
    _fingerprinter.run(mol=mol)
    indices = _fingerprinter.get_fingerprint_at_level().indices
    if return_idx: return indices
    e3fp = np.zeros(1024, dtype=np.int8)
    e3fp[indices] = 1
    return e3fp

def cloud2e3fp(coord, number): return mol2e3fp(cloud2mol(coord, number))

def smiles2fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=512)
    bv = mfpgen.GetFingerprint(mol)
    # bv = MACCSkeys.GenMACCSKeys(mol)
    arr = np.array(bv.ToList(), dtype=np.int32)
    return arr

def cloud2fingerprint(coord, number):
    smiles = cloud2smiles(coord, number)
    return smiles, smiles2fingerprint(smiles)

def cloud2info(coord, number, i):
    smiles = cloud2smiles(coord, number)
    return smiles2fingerprint(smiles), smiles
    # obmol = cloud2obmol(coord, number)
    # smiles = _obconvertcan.WriteString(obmol).strip()
    # mol = obmol2mol(obmol, i)
    # # maccs = mol2maccs(mol)
    # mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=512)
    # bv = mfpgen.GetFingerprint(mol)
    # morgan = np.array(bv.ToList(), dtype=np.int64)
    # # e3fp = np.zeros(1024, dtype=np.int8) if (number == 1).all() else mol2e3fp(mol)
    # # return maccs, e3fp, smiles
    # return morgan, smiles

def _cloud2info(args): return cloud2info(*args)
        
def clouds2info(coords, numbers, mp=None, progress=True):
    # maccss = np.zeros((len(coords), 192), dtype=np.int32)
    # e3fps = np.zeros((len(coords), 1024), dtype=np.int32)
    morgans = np.zeros((len(coords), 512), dtype=np.int32)
    smiless = []

    args = zip(coords, numbers, range(len(numbers)))
    if mp is None: mp = len(coords) > 20000
    if mp: executor = ProcessPoolExecutor(); calc = executor.map(_cloud2info, args, chunksize=64)
    else: calc = map(_cloud2info, args)
    for i, info in enumerate(tqdm(calc, desc='Calculating Fingerprint', total=len(coords), mininterval=0.1) if progress else calc):
        # print(i)
        morgan, smiles = info
        # maccs, e3fp, smiles = info
        morgans[i, :] = morgan
        # maccss[i, :len(maccs)] = maccs
        # e3fps[i] = e3fp
        smiless.append(smiles)
    
    if mp: executor.shutdown()
        
    bit_weights = 1 << np.arange(63, -1, -1, dtype=np.int64)
    # maccss = torch.from_numpy(maccss.reshape(-1, 6, 32) @ bit_weights)
    # e3fps = torch.from_numpy(e3fps.reshape(-1, 32, 32) @ bit_weights)
    morgans =  torch.from_numpy(morgans.reshape(-1, 8, 64) @ bit_weights)
    smiless = np.array(smiless)
    # return maccss, e3fps, smiless
    return morgans, smiless

def _smiles2maccs(smiles): return mol2maccs(smiles2mol(smiles))

def smiles2maccs(smiles, mp=None, progress=True):
    maccss = np.zeros((len(smiles), 192), dtype=np.int32)

    if mp is None: mp = len(smiles) > 20000
    if mp: executor = ProcessPoolExecutor(); calc = executor.map(_smiles2maccs, smiles, chunksize=64)
    else: calc = map(_smiles2maccs, smiles)
    for i, maccs in enumerate(tqdm(calc, desc='Calculating Fingerprint', total=len(smiles), mininterval=0.1) if progress else calc):
        maccss[i, :len(maccs)] = maccs
    if mp: executor.shutdown()
        
    bit_weights = 1 << np.arange(31, -1, -1, dtype=np.int32)
    return torch.from_numpy(maccss.reshape(-1, 6, 32) @ bit_weights)

def _cloud2smiles(args): return cloud2smiles(*args)
     
def clouds2smiles(coords, numbers, mp=None, progress=True):
    args = zip(coords, numbers)
    if mp is None: mp = len(coords) > 20000
    if mp: executor = ProcessPoolExecutor(); calc = executor.map(_cloud2smiles, args, chunksize=64)
    else: calc = map(_cloud2smiles, args)

    smiles = list(tqdm(calc, desc='Generating SMILES', total=len(coords), mininterval=0.1) if progress else calc)
    if mp: executor.shutdown()

    return np.array(smiles)

def smiles2cansmiles(smiles):
    obconversion = openbabel.OBConversion()
    obconversion.SetInAndOutFormats("smi", "can")
    mol = openbabel.OBMol()
    obconversion.ReadString(mol, smiles)
    return obconversion.WriteString(mol).strip()

def smiles2iupac(smiles):
    '''Requires internet connection. Max 5 requests per second, 400 requests per minute.'''
    comps = pcp.get_compounds(smiles, 'smiles')
    return comps[0].iupac_name if comps else None
