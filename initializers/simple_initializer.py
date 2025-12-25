import torch
from torch import device
from torch.nn import Embedding, Sequential, Linear, ReLU
from .initializer import Initializer
from .edge_initializer import EdgeInitializer

class SimpleInitializer(Initializer):
    """
    Initializes node embeddings with an MLP of atomic number and charge embeddings.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                 atom_embedding_size: int,
                 device: device,
                 **kwargs):
        super().__init__(atom_embedding_size, 1, device)
        # Unique atomic numbers: 1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53
        self.number_embedding = Embedding(54, atom_embedding_size)
        # Unique charges: -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
        self.charge_embedding = Embedding(18, atom_embedding_size)
        self.mlp = Sequential(Linear(2 * atom_embedding_size, 2 * atom_embedding_size),
                              ReLU(),
                              Linear(2 * atom_embedding_size, 2 * atom_embedding_size),
                              ReLU(),
                              Linear(2 * atom_embedding_size, atom_embedding_size))

    def forward(self, batch):
        batch = batch.clone()
        num_embed = self.number_embedding(batch.numbers.int()) # [num_atoms, atom_embedding_size]
        char_embed = self.charge_embedding((batch.charge + 8).int())[batch.batch] # [num_atoms, atom_embedding_size]
        batch.x = self.mlp(torch.concat([num_embed, char_embed], dim=1)) # [num_atoms, atom_embedding_size]
        return batch

class SimpleEdgeInitializer(Initializer):
    """
    Initializes node embeddings with an MLP of atomic number and charge embeddings and edge embeddings with distances.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        max_dist (float, optional): Maximum distance to include as an edge.
        max_edges (int, optional): Maximum number of edges in each molecule.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                 atom_embedding_size: int,
                 max_dist: float | None, 
                 max_edges: float | None,
                 device: device,
                 **kwargs):
        super().__init__(atom_embedding_size, 1, device)
        self.simple_init = SimpleInitializer(atom_embedding_size, device)
        self.edge_init = EdgeInitializer(max_dist, max_edges, device)

    def forward(self, batch):
        return self.edge_init(self.simple_init(batch))