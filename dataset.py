import os, glob
import bisect
from pathlib import Path
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data
import torch
from torch import Tensor

mmap = {'mmap': True} if torch.__version__ >= '2' else {}

def collate_fn(data_list):
    # return data_list
    return MoleculeBatch.from_data_list(data_list)

class MoleculeContainer:
    x: Tensor # [num_atoms, atom_embedding_size]
    coord: Tensor # [num_atoms, 3]
    charge: Tensor # []
    numbers: Tensor # [num_atoms]
    energy: Tensor # []
    dipole: Tensor # [3]
    quadrupole: Tensor # [6]
    fingerprint: Tensor # [6]
    edge_index: Tensor # [2, num_edges]
    edge_attr: Tensor # [num_edges, bond_embedding_size]
    
    @property 
    def num_atoms(self): return len(self.coord)
    @property 
    def num_edges(self): return self.edge_index.shape[1]

class MoleculeData(Data, MoleculeContainer):
    pass
    
class MoleculeBatch(Batch, MoleculeContainer):
    batch: Tensor # [num_atoms]
    edge_batch: Tensor # [num_edges]
    ptr: Tensor # [batch_size + 1]

    @property 
    def num_molecules(self): return self.batch_size
    @property
    def batch_size(self): return len(self.charge)

    @classmethod
    def from_data_list(cls, data_list, follow_batch = None, exclude_keys = None):
        x = getattr(data_list[0], 'x', None) is None
        if x:
            data_list = [data.clone() for data in data_list]
            for data in data_list: data.x = data.numbers
        res = super().from_data_list(data_list, follow_batch, exclude_keys)
        if x: 
            res.x = None
            del res._slice_dict['x']
            del res._inc_dict['x']
        return res

class MoleculeDataset(Dataset, MoleculeContainer):
    section: Tensor # [num_atoms]
    
    """Dataset class to load from the AIMNet2 dataset containing structural
    information on a variety of molecules

    Args:
        data_dir: directory of npz files that will be opened
        Each npz file contains a numpy array of torch.geometric data objects
    """
    def __init__(self, data_dir, preload=False, include_idx=False):
        """
        the function will only store some information about aggregate length
        """
        self.preload = preload
        self.paths = glob.glob(os.path.join(data_dir, '*.pt'))
        self.section_id = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(self.paths)}
        self.aggregate_lengths = [0]
        self.data = []
        if len(self.paths) == 0: raise Exception('Data directory must contain at least one .pt file containing data')
        for path in self.paths:
            data = torch.load(path, map_location='cpu', weights_only=False, **mmap)
            if preload: self.data.append(data)
            num_structures = data['coord'].shape[0]
            self.aggregate_lengths.append(self.aggregate_lengths[-1] + num_structures)
            self.has_charge = ('charge' in data.keys())
        self.attr_names = list(data.keys())
        if not self.has_charge: self.attr_names += ['charge']
        self.include_idx = include_idx
        # aggregate_lengths[i] == how many samples are in all files
        # indexed from 0 to i exclusive

    def section_to_batch(self, section: str | int):
        batch: MoleculeBatch = MoleculeBatch(_base_cls=MoleculeData)
        i = self.section_id[section] if isinstance(section, str) else section
        if self.preload: data = self.data[i]
        else: data = torch.load(self.paths[i], map_location='cpu', weights_only=False, **mmap)
        if not self.has_charge: data['charge'] = torch.zeros(len(data['coord']), dtype=torch.int8)
        for k, v in data.items(): setattr(batch, k, v.view(-1, *v.shape[2:]))
        batch._slice_dict = {k: (1 if len(v.shape) == 1 else v.shape[1]) * torch.arange(len(v) + 1) for k, v in data.items()}
        batch._inc_dict = {k: torch.zeros(len(v)) for k, v in data.items()} # No edges
        batch.batch = torch.arange(len(data['coord'])).unsqueeze(1).expand(-1, data['coord'].shape[1]).reshape(-1)
        batch.ptr = data['coord'].shape[1] * torch.arange(len(data['coord']) + 1)
        return batch

    @property
    def section(self):
        return torch.arange(len(self.section_id)).repeat_interleave(torch.diff(torch.tensor(self.aggregate_lengths)))

    def sections(self):
        return {name:self.section_to_batch(i) for name, i in self.section_id.items()}

    def batch(self):
        sections = self.sections().values()
        batch: MoleculeBatch = MoleculeBatch(_base_cls=MoleculeData)
        batch._slice_dict = {}
        batch._inc_dict = {}
        for attr in self.attr_names:
            values = torch.concat([getattr(s, attr) for s in sections])
            setattr(batch, attr, values)

            lengths = torch.tensor([0] + [s._slice_dict[attr][-1] for s in sections]).cumsum(0)
            slices = torch.concat([s._slice_dict[attr][:-1] + o for s, o in zip(sections, lengths)] + [lengths[[-1]]])
            batch._slice_dict[attr] = slices
            batch._inc_dict[attr] = torch.zeros(len(slices) - 1)
        batch.ptr = batch._slice_dict['coord'].clone()
        batch.batch = torch.concat([s.batch + o for s, o in zip(sections, self.aggregate_lengths)])
        return batch

    def __getattr__(self, name):
        out = []
        for i, path in enumerate(self.paths):
            if self.preload: data = self.data[i]
            else: data = torch.load(path, map_location='cpu', weights_only=False, **mmap)
            if name == 'charge' and not self.has_charge: data['charge'] = torch.zeros(len(data['coord']), dtype=torch.int8)
            if name not in data: raise AttributeError(f"'MoleculeDataset' object has no attribute '{name}'")
            out.append(data[name].view(-1, *data[name].shape[2:]))
        return torch.concat(out)

    def __len__(self):
        return self.aggregate_lengths[-1]

    def __getitem__(self, index) -> MoleculeData:
        '''
        returns a torch.geometric.Data object (graphlike) with bare minimum
        attributes:

        natoms: number of atoms (n), scalar
        pos: n x 3 coordinates
        atomic_numbers: n x 1 numbers encoding atomic number (1 = H, etc.)
        y: energy that's predicted
        force: empty (not used for now, but will be important when actual
        equivariant properties are used)

        Modification to consider: have __init__ take in list of args to be
        parsed as attributes, omitted for now because converting "coord" to
        "pos" is annoying
        '''

        file_idx = bisect.bisect_right(self.aggregate_lengths[1:], index)
        elem_idx = index - self.aggregate_lengths[file_idx]
        # can load during __getitem__ because we are preloading (num_workers > 0)
        # more memory efficient for large datasets.
        if self.preload: data = self.data[file_idx]
        else: data = torch.load(self.paths[file_idx], map_location='cpu', weights_only=False, **mmap)
        return MoleculeData(**{k:v[elem_idx] for k, v in data.items()},
                            **({} if self.has_charge else {'charge': torch.tensor(0, dtype=torch.int8)}),
                            **({'idx':index} if self.include_idx else {}))
    
        # NOTE: coord must be x instead of other name to ensure that
        # internally, torch_geometric creates a batch.batch class

class InitializedMoleculeDataset(Dataset):
    def __init__(self, data_dir, preload=False):
        super().__init__()

        self.preload = preload
        self.paths = glob.glob(os.path.join(data_dir, '*.pt'))
        self.data = []
        self.aggregate_lengths = [0]

        for path in self.paths:
            data = torch.load(path, map_location='cpu', **mmap)
            if preload: self.data.append(data)
            num_structures = data['coord'].shape[0]
            self.aggregate_lengths.append(self.aggregate_lengths[-1] + num_structures)
        self.aggregate_lengths.pop(0)

    def __len__(self):
        return self.aggregate_lengths[-1]

    def __getitem__(self, idx) -> MoleculeData:
        file_idx = bisect.bisect_right(self.aggregate_lengths, idx)
        offset = 0 if file_idx == 0 else self.aggregate_lengths[file_idx - 1]
        elem_idx = idx - offset
        
        if self.preload: data = self.data[file_idx]
        else: data = torch.load(self.paths[file_idx], map_location='cpu', weights_only=False, **mmap)
        return MoleculeData(x=data['coord'][elem_idx], 
                            section=file_idx,
                            **{k:v[elem_idx] for k, v in data.items()})
    
class Ani2xBBDataset(Dataset):
    """Dataset class to load from the Ani npz files containing structural
    information on a variety of elements

    This structure will not store datapoints between function calls, because
    the dataset may be very large, and I think GPU memory is something I should
    be mindful of (check this with Shuhao)

    Args:
        paths: list of npz files that will be opened
    """
    def __init__(self, paths, devices=list(), batch_device="cpu"): # optional parameters with aliasable values will cause a world of hurt
        """
        the function will only store some information about aggregate length
        """
        self.cached_data = {}
        # shouldn't be a class attribute since datasets
        # don't need to communicate with each other unless you have multiple
        self.paths = paths
        self.aggregate_lengths = [0]
        self.num_atoms = []
        self.npz_files = {}
        self.devices = devices
        for path in paths:
            if not os.path.exists(path):
                raise Exception(f"file {path} does not exist")
            npz_file = np.load(path)
            num_structures = npz_file["_id"].shape[0]
            self.aggregate_lengths.append(self.aggregate_lengths[-1] + num_structures)
            self.npz_files[path] = path
            self.num_atoms.append(-1)
            # cached length
        self.aggregate_lengths.pop(0)
        # aggregate_lengths[i] == how many samples are in all files
        # indexed from 0 to i inclusive

    def __len__(self):
        return self.aggregate_lengths[-1]

    def __getitem__(self, index):
        '''
        returns a torch.geometric.Data object (graphlike) with bare minimum
        attributes:

        natoms: number of atoms (n), scalar
        pos: n x 3 coordinates
        atomic_numbers: n x 1 numbers encoding atomic number (1 = H, etc.)
        y: energy that's predicted
        force: empty (not used for now, but will be important when actual
        equivariant properties are used)

        Modification to consider: have __init__ take in list of args to be
        parsed as attributes, omitted for now because converting "coord" to
        "pos" is annoying
        '''

        file_idx = bisect.bisect_right(self.aggregate_lengths, index)
        offset = 0 if file_idx == 0 else self.aggregate_lengths[file_idx - 1]
        elem_idx = index - offset
        npz_file = np.load(self.paths[file_idx], mmap_mode="r")
        if self.num_atoms[file_idx] == -1:
            num_atoms = torch.as_tensor(npz_file["coord"][elem_idx].shape) // 3
            self.num_atoms[file_idx] = num_atoms
        natoms = self.num_atoms[file_idx]
        if natoms in self.cached_data:
            return Data(
                    x=torch.reshape(self.cached_data[natoms]["coord"][elem_idx], (natoms, 3)).to(dtype=torch.float32),
                    # TODO: why am i reshaping every time?? just reshape beforehand smh
                    numbers=self.cached_data[natoms]["numbers"][elem_idx],
                    charge=self.cached_data[natoms]["charge"][elem_idx],
                    y=self.cached_data[natoms]["b973c.b973c.total_energy"][elem_idx].unsqueeze(-1).unsqueeze(-1)
                    )

        # stores as much into gpu before switching to cpu
        self.cached_data[natoms] = {}
        for device in self.devices:
            try:
                self.cached_data[natoms]["coord"] = torch.as_tensor(npz_file["coord"]).to(device)
                self.cached_data[natoms]["numbers"] = torch.as_tensor(
                    npz_file["numbers"]).to(device)
                self.cached_data[natoms]["b973c.b973c.total_energy"] = torch.as_tensor(
                    npz_file["b973c.b973c.total_energy"]).to(device)
                self.cached_data[natoms]["charge"] = torch.as_tensor(npz_file["charge"]).to(device)
                return Data(
                    x=torch.reshape(self.cached_data[natoms]["coord"][elem_idx], (natoms, 3)).to(dtype=torch.float32),
                    # TODO: why am i reshaping every time?? just reshape beforehand smh
                    numbers=self.cached_data[natoms]["numbers"][elem_idx],
                    charge=self.cached_data[natoms]["charge"][elem_idx],
                    y=self.cached_data[natoms]["b973c.b973c.total_energy"][elem_idx].unsqueeze(-1).unsqueeze(-1)
                    ) # return if possible
            except:
                continue
        # otherwise, we have to move it to cpu:
        self.cached_data[natoms]["coord"] = torch.as_tensor(npz_file["coord"]).to("cpu")
        self.cached_data[natoms]["numbers"] = torch.as_tensor(
            npz_file["numbers"]).to("cpu")
        self.cached_data[natoms]["b973c.b973c.total_energy"] = torch.as_tensor(
            npz_file["b973c.b973c.total_energy"]).to("cpu")
        self.cached_data[natoms]["charge"] = torch.as_tensor(npz_file["charge"]).to("cpu")
        return Data(
                    x=torch.reshape(self.cached_data[natoms]["coord"][elem_idx], (natoms, 3)).to(dtype=torch.float32),
                    # TODO: why am i reshaping every time?? just reshape beforehand smh
                    numbers=self.cached_data[natoms]["numbers"][elem_idx],
                    charge=self.cached_data[natoms]["charge"][elem_idx],
                    y=self.cached_data[natoms]["b973c.b973c.total_energy"][elem_idx].unsqueeze(-1).unsqueeze(-1)
                    ) # return if possible