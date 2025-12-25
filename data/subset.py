import os, sys, glob
import numpy as np
import torch
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils import *
import time

def subset(
    attributes: list[str] | dict[str, str],
    processed_dir: str,
    out_dir: str,
    max_molecules: None | int = None,
    min_molecules: None | int = None,
    scale_by: None | float = None,
    filter_smiles: None | dict[str, str] | list[str] = None,
    smiles_file: str | None = None,
):
    """
    Subsets preprocessed data for faster processing during model runtime. Preprocessed data must include 'numbers' and 'coord' as attributes.
    
    Args:
        attributes (list[str] | dict[str, str]): List of molecule attributes names to include in the dataset. Use a dictionary to map stored names to attribute names.
        processed_dir (str): Directory to preprocessed data files.
        out_dir (str): Output directory to create train, validation, and test directories. 
        max_molecules (int, optional): Maximum total number of molecules for each section. Dataset is sectioned by molecule type if `filter_smiles` is defined, otherwise by molecule size.
        min_molecules (int, optional): Minimum total number of molecules needed to store each section. Dataset is sectioned by molecule type if `filter_smiles` is defined, otherwise by molecule size.
        scale_by (float, optional): Proportion of processed dataset to include. 0 < scale_by < 1.
        filter_smiles (dict[str, str] | list[str], optional): List of smiles to filter for. Use dictionary to map names to smiles. Dataset will be sectioned by smiles.
        smiles_file (str, optional): Path to SMILES array .npy file.

    """
    assert scale_by == None or (0 < scale_by < 1), 'Scale must be between 0 and 1, exclusive.'
    assert filter_smiles is None or smiles_file is not None, '`smiles_file` must be included to use `filter_smiles`.'
    # Make sure output directories exists, creating one if it doesn't
    os.makedirs(out_dir, exist_ok=True)

    if isinstance(attributes, list): attributes = {a:a for a in attributes}

    if filter_smiles is not None: 
        has_smiles_names = not isinstance(filter_smiles, list)
        if not has_smiles_names: filter_smiles = {s:s for s in filter_smiles}
        filter_smiles = {k:smiles2cansmiles(v) for k,v in filter_smiles.items()}
        idx_map = {s: i for i, s in enumerate(np.load(smiles_file))}
        smiles_idx = {}
        for name, smiles in filter_smiles.items():
            idx = idx_map.get(smiles, None)
            if idx is None: print(f'Warning:{f" {name} with" if has_smiles_names else ""} SMILES {smiles} does not exist in the dataset and will be skipped.')
            else: smiles_idx[name] = idx

    paths = glob.glob(os.path.join(processed_dir, '*.pt'))

    # Parse attribute shapes and types
    attribute_info = {}
    for path in paths:
        data = torch.load(path, mmap=True)
        for name, attr in attributes.items():
            shape = np.array(data[attr].shape[1:], dtype=int)
            if name not in attribute_info: attribute_info[name] = {'shape':shape, 'type':data[attr].dtype}
            elif any(attribute_info[name]['shape'] != shape):
                attribute_info[name]['shape'][attribute_info[name]['shape'] != shape] = -1
    
    num_sections = len(paths) if filter_smiles is None else len(filter_smiles)
    section_info = {}
    with tqdm(total=num_sections, desc='Generating Sections') as bar:
        for path in paths:
            data = torch.load(path, mmap=True)
            _, num_atoms = data['numbers'].shape
            
            if filter_smiles is not None: 
                sections = {}
                for name, idx in smiles_idx.items():
                    mask = (data['smiles'] == idx)
                    if mask.sum() == 0: continue
                    sections[name] = {k:v[mask] if len(mask) == len(v) else v for k,v in data.items()}
            else: sections = {f'{num_atoms:03}': data}
            
            for name, data in sections.items():
                num_mols, _ = data['numbers'].shape
                if num_mols == 0: bar.update(1); continue # Should never happen
                # Shuffle and subset
                shuffled = np.arange(0, num_mols)
                np.random.shuffle(shuffled)
                if scale_by is not None: num_mols = int(num_mols * scale_by)
                if max_molecules is not None: num_mols = min(num_mols, max_molecules)
                if min_molecules is not None and num_mols < min_molecules: bar.update(1); continue
                shuffled = shuffled[:num_mols]
                
                for k, info in attribute_info.items():
                    if len(info['shape']) > 0 and info['shape'][0] != -1: 
                        data[attributes[k]] = data[attributes[k]].unsqueeze(1)

                data = {k: data[v][shuffled] for k, v in attributes.items()}
                file = os.path.join(out_dir, f'{name}.pt')
                torch.save(data, file)
                section_info[name] = {'mols':num_mols, 'atoms':num_atoms, 'size': os.path.getsize(file)}
                bar.update(1)

    for info in attribute_info.values():
        if len(info['shape']) == 0 or info['shape'][0] != -1:
            info['shape'] = np.concatenate([[1], info['shape']])

    total_size = sum(v['size'] for v in section_info.values())
    total_mols = sum(v['mols'] for v in section_info.values())
    total_atoms = sum(v['atoms'] * v['mols'] for v in section_info.values())


    for u in ['B', 'KB', 'MB']:
        if total_size < 1024: size_str = f"{total_size:.2f}{u}"; break
        total_size /= 1024
    else: size_str = f"{total_size:.2f}GB"


    with open(os.path.join(out_dir, 'info.txt'), 'w') as f:
        f.write("=======================\n")
        f.write("  Dataset Information\n")
        f.write("=======================\n\n")
        
        f.write(f"Processed Data Directory:\n")
        f.write(f"  - Path: {processed_dir}\n")
        f.write(f"  - Size: {size_str}\n\n")
        
        f.write("Attribute Information:\n")
        name_pad = max(len(l) for l in attributes.keys()) + 4
        type_pad = max(len(str(v['type'])) for v in attribute_info.values()) + 2
        for k, v in attributes.items():
            shape = ' x '.join([str(n) if n >= 0 else 'num_atoms' for n in attribute_info[k]['shape']])
            dtype = attribute_info[k]['type']
            f.write(f"  - {k:<{name_pad}} Type: {f'{dtype},':<{type_pad}} Shape: {shape}\n")
        f.write("\n")

        if max_molecules is not None or min_molecules is not None or scale_by is not None:
            f.write(f"Subset Settings:\n")
            if max_molecules is not None: f.write(f"  - Maximum Molecules Per Section: {max_molecules}\n")
            if min_molecules is not None: f.write(f"  - Minimum Molecules Per Section: {min_molecules}\n")
            if scale_by is not None: f.write(f"  - Dataset Scale: {scale_by}\n")
            f.write("\n")

        f.write("Dataset Counts:\n")
        f.write(f"  - Molecules: {total_mols:,}\n")
        f.write(f"  - Atoms: {total_atoms:,}\n\n")

        f.write("Molecules Per Section:\n")
        pad = max(len(str(k)) for k in section_info.keys())
        for name, info in sorted(section_info.items()):
            f.write(f"  - {f'{name}:':<{pad+1}} {info['mols']:,}\n")


if __name__ == '__main__':
    subset(
        attributes={
            'coord': 'coord',
            'numbers': 'numbers',
            'charge': 'charge',
            # 'energy': 'energy_rel',
            # 'dipole': 'dipole',
            # 'quadrupole': 'quadrupole',
            # 'fingerprint': 'fingerprint',
            # 'smiles': 'smiles',
            'morgan': 'morgan',
            "smiles": "smiles"
        },

        processed_dir='data/aimnet/processed',
        # processed_dir='/storage/users/sheng_shu/encoder_data/aimnet/processed_fingerprints',
        
        # ----- SMALL SET -----
        # out_dir='data/aimnet/small',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/small',
        # max_molecules=200, # Semi-Uniform distribution
        # scale_by=0.0005,   # Preserved distribution
        # min_molecules=20,

        # ----- MEDIUM SET -----
        # out_dir='data/aimnet/medium',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/medium',
        # max_molecules=20000, # Semi-Uniform distribution
        # scale_by=0.05,       # Preserved distribution
        # min_molecules=20,

        # ----- LARGE SET -----
        # out_dir='data/aimnet/large',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/large',
        
        # ----- ETHANE SET -----
        # filter_smiles={'ethane': 'CC'},
        # smiles_file='data/aimnet/smiles.npy',
        # out_dir='data/aimnet/ethane',
        # smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/smiles.npy',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/ethane',

        # ----- ETHANOL SET -----
        # filter_smiles={"ethanol": "CCO",
        #                "dimethyl ether": "COC",
        #                "acetaldehyde": "CC=O"},
        # smiles_file='data/aimnet/smiles.npy',
        # out_dir='data/aimnet/ethanol',        
        # smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/smiles.npy',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/ethanol',

        # ----- CONFORMERS SET -----
        # max_molecules=50,
        # filter_smiles={"ethane": "CC",
        #                "ethanol": "CCO",
        #                "propane": "CCC",
        #                "1-propanol": "CCCO",
        #                "2-propanol": "CC(O)C",
        #                "butane": "CCCC",
        #                "1-butanol": "CCCCO",
        #                "2-butanol": "CCC(O)C"},
        # smiles_file='data/aimnet/smiles.npy',
        # out_dir='data/aimnet/conformers',
        # smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/smiles.npy',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/conformers',
    
        # ----- ALCOHOLS SET -----
        # max_molecules=50,
        # filter_smiles={"methanol": "CO",
        #                "ethanol": "CCO",
        #                "1-propanol": "CCCO",
        #                "2-propanol": "CC(O)C",
        #                "1-butanol": "CCCCO",
        #                "2-butanol": "CCC(O)C",
        #                'isobutanol': "OCC(C)C"},
        # smiles_file='data/aimnet/smiles.npy',
        # out_dir='data/aimnet/alcohols',
        # smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/smiles.npy',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/alcohols',

        # ----- FUNCTIONAL GROUPS SET -----
        # max_molecules=50,
        # filter_smiles={
        #     'methane': 'C',
        #     'ethane': 'CC',
        #     'propane': 'CCC',
        #     'butane': 'CCCC',
        #     'isobutane': 'CC(C)C',
        #     'methanol': 'CO',
        #     'ethanol': 'CCO',
        #     '1-propanol': 'CCCO',
        #     '2-propanol': 'CC(O)C',
        #     '1-butanol': 'CCCCO',
        #     '2-butanol': 'CCC(O)C',
        #     'acetone': 'CC(=O)C',
        #     'butanone': 'CCC(=O)C',
        #     'formaldehyde': 'C=O',
        #     'acetaldehyde': 'CC=O',
        #     'benzaldehyde': 'O=Cc1ccccc1',
        #     'acetic acid': 'CC(=O)O',
        #     'propanoic acid': 'CCC(=O)O',
        #     'butanoic acid': 'CCCC(=O)O',
        #     'benzoic acid': 'OC(=O)c1ccccc1',
        #     'methylamine': 'CN',
        #     'ethylamine': 'CCN',
        #     'dimethylamine': 'CN(C)C',
        #     'aniline': 'Nc1ccccc1',
        #     'acetamide': 'CC(=O)N',
        #     'formamide': 'NC=O',
        #     'urea': 'NC(=O)N',
        #     'benzene': 'c1ccccc1',
        #     'toluene': 'Cc1ccccc1',
        #     'xylene': 'Cc1ccccc1C',
        #     'styrene': 'C=Cc1ccccc1',
        #     'chlorobenzene': 'Clc1ccccc1',
        #     'bromobenzene': 'Brc1ccccc1',
        #     'chloromethane': 'CCl',
        #     'chloroethane': 'CCCl',
        #     'bromomethane': 'CBr',
        #     'bromoethane': 'CCBr',
        #     'acetyl chloride': 'CC(=O)Cl',
        #     'benzoyl chloride': 'ClC(=O)c1ccccc1',
        #     'methyl acetate': 'COC(=O)C',
        #     'ethyl acetate': 'CCOC(=O)C',
        #     'vinyl acetate': 'CC(=O)OC=C',
        #     'cyclopentanone': 'O=C1CCCC1',
        #     'cyclohexanone': 'O=C1CCCCC1',
        #     'cyclopentane': 'C1CCCC1',
        #     'cyclohexane': 'C1CCCCC1',
        #     'ethyne': 'C#C',
        #     'propene': 'CC=C',
        #     '1-butene': 'CCC=C',
        #     '2-butene': 'CC=CC',
        #     '1,1-dibromoethane': 'CC(Br)Br',
        #     '1,2-dibromoethane': 'BrCCBr',
        #     '1,2-dibromobenzene': 'Brc1ccccc1Br',
        #     '1,3-dibromobenzene': 'Brc1cccc(c1)Br',
        #     '1,4-dibromobenzene': 'Brc1ccc(cc1)Br',
        #     'dimethyl ether': 'COC',
        #     'diethyl ether': 'CCOCC',
        #     'phenol': 'Oc1ccccc1',
        #     'thiophenol': 'Sc1ccccc1',
        #     'pyridine': 'c1cccnc1',
        #     '2-methylpyridine': 'Cc1ccccn1',
        #     '3-methylpyridine': 'Cc1cccnc1',
        #     '4-methylpyridine': 'Cc1ccncc1',
        #     'furan': 'c1ccco1',
        #     '2-methylfuran': 'Cc1ccco1',
        #     '3-methylfuran': 'Cc1cocc1',
        # },
        # smiles_file='data/aimnet/smiles.npy',
        # out_dir='data/aimnet/fn_groups',
        # smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/smiles.npy',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/conformers',


        # ----- BENZENE SET -----
        # max_molecules=50,
        # filter_smiles={"toluene": "Cc1ccccc1",
        #                "o-cresol": "Cc1ccccc1O",
        #                "m-cresol": "Cc1cccc(c1)O",
        #                "p-cresol": "Cc1ccc(cc1)O",
        #                "o-methylbenzyl alcohol": "OCc1ccccc1C",
        #                "m-methylbenzyl alcohol": "OCc1cccc(c1)C",
        #                "p-methylbenzyl alcohol": "OCc1ccc(cc1)C"},
        # smiles_file='data/aimnet/smiles.npy',
        # out_dir='data/aimnet/benzene',
        # smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/smiles.npy',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/benzene',


        # ----- ALKANE SET -----
        max_molecules=50,
        filter_smiles={"methane": "C",
                       "ethane":  "CC",
                       "propane": "CCC",
                       "butane":  "CCCC",
                       "pentane": "CCCCC",
                       "hexane":  "CCCCCC",
                       "heptane": "CCCCCCC"},
        smiles_file='data/aimnet/smiles.npy',
        out_dir='data/aimnet/alkane',
        # smiles_file='/storage/users/sheng_shu/encoder_data/aimnet/smiles.npy',
        # out_dir='/storage/users/sheng_shu/encoder_data/aimnet/alkane',
    )

    # subset(
    #     attributes={
    #         'coord': 'coord',
    #         'numbers': 'numbers',
    #         'gap': 'gap',
    #         'zpve': 'zpve',
    #         'energy': 'energy_rel',
    #         'enthalpy': 'enthalpy_rel',
    #         'free_energy': 'free_energy_rel',
    #         'heat_cap': 'heat_cap',
    #         'atom_energy': 'atom_energy',
    #         'atom_enthalpy': 'atom_enthalpy',
    #         'atom_free_energy': 'atom_free_energy',
    #         'fingerprint': 'maccs',
    #         'smiles': 'smiles',
    #     },

    #     processed_dir='data/qm9/processed',
    #     # processed_dir='/storage/users/sheng_shu/encoder_data/aimnet/processed_fingerprints',

    #     out_dir='data/qm9/data'
    # )
        