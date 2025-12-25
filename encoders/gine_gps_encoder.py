from .encoder import Encoder
from torch.nn import Sequential, ModuleList, Linear, ReLU
from torch_geometric.nn import GINEConv, GPSConv
from torch import device
import torch

class GINEGPSLayer(Encoder):
    """
    A layer for `GINEGPSEncoder`.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        num_attention_heads (int): Number of attention heads in each transformer layer.
        dropout_rate (float): Dropout rate used in transformer layers.
        batch_norm (bool): Whether to apply batch normalization after each transformer layer. 
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                num_attention_heads: int,
                dropout_rate: float,
                batch_norm: bool,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size,
                         bond_embedding_size,
                         device)
        
        self.batch_norm = batch_norm

        nn = Sequential(Linear(atom_embedding_size, atom_embedding_size),
                        ReLU(),
                        Linear(atom_embedding_size, atom_embedding_size))
        
        gconv = GINEConv(nn, 
                         edge_dim=bond_embedding_size)
        
        self.gps = GPSConv(atom_embedding_size, 
                           gconv,
                           num_attention_heads,
                           dropout_rate,
                           norm="batch_norm" if self.batch_norm else None)
        
    def forward(self, x, edge_index, edge_attr, batch):
        y = self.gps(x, edge_index, batch=batch, edge_attr=edge_attr)
        return y

class GINEGPSEncoder(Encoder):
    """
    An encoder for molecules using `torch_geometric.nn.GPSConv` layers with 
    `torch_geometric.nn.GINEConv` as the MPNN.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        num_attention_heads (int): Number of attention heads in each transformer layer.
        num_transformer_layers (int): Number of transformer layers.
        dropout_rate (float): Dropout rate used in transformer layers.
        batch_norm (bool): Whether to apply batch normalization after each transformer layer.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                num_attention_heads: int,
                num_transformer_layers: int,
                dropout_rate: float,
                batch_norm: bool,
                device,
                concat_layers: bool = False,
                **kwargs):
        super().__init__(atom_embedding_size, 
                         bond_embedding_size,
                         device)
        self.concat_layers = concat_layers
        if concat_layers: self.out_atom_embedding_size = atom_embedding_size * num_transformer_layers
        # Initialize layers
        self.layers = ModuleList(
            [GINEGPSLayer(atom_embedding_size,
                          bond_embedding_size,
                          num_attention_heads,
                          dropout_rate,
                          batch_norm,
                          device) for _ in range(num_transformer_layers)])

    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        xs = []
        for layer in self.layers: 
            x = layer(x, batch.edge_index, batch.edge_attr, batch.batch) # [num_atoms, atom_embedding_size]
            if self.concat_layers: xs.append(x)
        if self.concat_layers: x = torch.concat(xs, 1)
        return x