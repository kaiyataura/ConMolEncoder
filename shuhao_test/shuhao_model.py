import numpy as np
from pathlib import Path
import torch
from torch_geometric.data import Data

MODEL_FILE = Path('initializers/aimnet_model.jpt')

def EdgesOfFCGraph(N):
    # generate edges of an undirected fully-connected graph with N nodes
    # excluding self-loops
    return [[i, j] for i in range(N) for j in range(N) if i!=j]

class AIMNetEncoder():
    def __init__(self, model_file=MODEL_FILE, device='cuda:0'):
        self.device = device
        self.model = torch.jit.load(model_file, map_location=device)
    
    def __call__(self, batch_inp):
        out = self.model(batch_inp)
        AIMs = out['aim']   #(batch_size, n_atoms, 256)
        distances = out['d_ij']   #(batch_size, n_atoms, n_atoms)

        return AIMs, distances
    
class STDToProcessedGraphs():
    def __init__(self, to_read, properties, encoder, save_to=Path('./processed/'), device='cuda:0', batch_size=16):
        self.to_read = to_read   # list of .npz files to read
        self.properties = properties   #keywords to read from .npz files to form y
        self.encoder = encoder
        self.save_to = save_to
        self.batch_size = batch_size
        self.device = device

        self.current_index = 0

    def process(self):
        ###TODO:
        # accelerate this by async IO
        for file in self.to_read:
            db = dict(np.load(file))

            # temporarily assume properties are all scalars
            y = np.array([db[k] for k in self.properties])
            y = torch.tensor(y.T)
            if y.shape[1] == 1:
                y = y.squeeze(0)

            N, Na = db['numbers'].shape   # number of conformers, number of atoms per conformer

            ###!!!
            # assuming the npz files are size-grouped, which means all conformers 
            # in each file have the same number of atoms, and there is no paddings
            # you only need to do this preprocessing once for the entire dataset
            # so better to shape the input instead of making it to accept paddings

            # mask to get the distances of each "edge" in the imagined fully-connected graph
            mask = torch.ones((Na, Na), dtype=torch.bool).fill_diagonal_(False)
            
            # all conformers share the same edges since we assume they are all fully-connected graph
            edge_indices = torch.tensor(EdgesOfFCGraph(Na), dtype=torch.long).to(self.device)
            edge_indices = edge_indices.T
            

            inp = dict(
                    coord=torch.tensor(db['coord']).to(self.device),
                    numbers=torch.tensor(db['numbers']).to(self.device),
                    #charge=torch.tensor(data['charge'][batch_idx]).to(self.device),   #temporarily working on neutral data
                    charge=torch.zeros(len(db['coord']), dtype=torch.float32).to(self.device),
                )

            AIMs, dij = self.encoder(inp)
            distances = dij[mask.repeat(len(db['coord']), 1, 1)].reshape(len(db['coord']), -1 ,1)   # distances between each possible pair of atoms

            batch_y = y[batch_idx]
            for i in range(batch_size):
                data = Data(x=AIMs[i], edge_index=edge_indices, edge_attr=distances[i], y=batch_y[i])
                torch.save(data, self.save_to / f'data_{self.current_index}.pt')
                self.current_index += 1

def preprocess(data_file):
    data = torch.load(data_file, map_location='cpu', mmap=True)
    sizes = [[] for _ in range(30)]
    for x in data: sizes[x['pos'].shape[0]].append(x)
    for size, L in enumerate(sizes):
        if len(L) == 0: continue
        dat = {k:[] for k in ['coord', 'numbers', 'y']}
        for x in L:
            dat['coord'].append(x['pos'])
            dat['numbers'].append(x['z'])
            dat['y'].append(x['y'][:,4])
        dat = {k:np.array(v) for k, v in dat.items()}
        np.savez(f'raw/processed/{size:03}.npz', **dat)


if __name__ == '__main__':
    # preprocess('raw/qm9_v3.pt')
    proc = STDToProcessedGraphs([f'raw/processed/{i:03}.npz' for i in range(3, 30)],
                                ['y'],
                                AIMNetEncoder(),
                                'processed/',
                                'cpu')