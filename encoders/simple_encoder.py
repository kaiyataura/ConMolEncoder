from .encoder import Encoder
from torch.nn import Sequential, ReLU, Linear
from torch_geometric.nn import TransformerConv
from torch import device

class SimpleEncoder(Encoder):
    """
    A simple encoder for molecules using an MLP on atomic embeddings.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size, 
                         bond_embedding_size,
                         device)
        # Initialize layers
        self.atom_mlp = Sequential(Linear(atom_embedding_size, 2 * atom_embedding_size), 
                                   ReLU(),
                                   Linear(2 * atom_embedding_size, 2 * atom_embedding_size), 
                                   ReLU(),
                                   Linear(2 * atom_embedding_size, atom_embedding_size))
        
    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        y = self.atom_mlp(x) # [num_atoms, atom_embedding_size]
        return y