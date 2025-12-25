from .encoder import EncoderAggregator
from aggregators.attention_pool_aggregator import AttentionPoolAggregator
from torch.nn import Sequential, ModuleList, Linear, ReLU
from torch_geometric.nn import GINEConv, GPSConv
from torch import device
import torch

class AttentionPoolGINEGPSLayer(EncoderAggregator):
    """
    A layer for `AttentionPoolGINEGPSEncoderAggregator`.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        molecular_embedding_size (int): Size of output molecular embedding
        num_virtual_nodes (int): Number of virtual nodes
        num_attention_heads (int): Number of attention heads to use
        dropout_rate (float): Dropout rate used in transformer layers.
        batch_norm (bool): Whether to apply batch normalization after each transformer layer.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                molecular_embedding_size: int,
                num_virtual_nodes: int,
                num_attention_heads: int,
                dropout_rate: float,
                batch_norm: bool,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size,
                         bond_embedding_size,
                         molecular_embedding_size,
                         device)
        
        self.batch_norm = batch_norm

        nn = Sequential(Linear(atom_embedding_size, atom_embedding_size),
                        ReLU(),
                        Linear(atom_embedding_size, atom_embedding_size))
        
        gconv = GINEConv(nn, edge_dim=bond_embedding_size)
        
        self.gps = GPSConv(atom_embedding_size, 
                           gconv,
                           num_attention_heads,
                           dropout_rate,
                           norm="batch_norm" if self.batch_norm else None)

        self.aggr = AttentionPoolAggregator(atom_embedding_size,
                                            molecular_embedding_size,
                                            num_virtual_nodes,
                                            num_attention_heads,
                                            device)
        
    def forward(self, x, batch):
        y = self.gps(x, batch.edge_index, batch=batch.batch, edge_attr=batch.edge_attr)
        h = self.aggr(y, batch)
        return h, y

class AttentionPoolGINEGPSEncoderAggregator(EncoderAggregator):
    """
    An encoder for molecules using `torch_geometric.nn.GPSConv` layers with 
    `torch_geometric.nn.GINEConv` as the MPNN. Uses an `AttentionPoolAggregator` layer on each 
    transformer layer, concatenating all aggregated embeddings.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        molecular_embedding_size (int): Size of output molecular embedding.
        num_virtual_nodes (int): Number of virtual nodes.
        num_attention_heads (int): Number of attention heads to use.
        num_transformer_layers (int): Number of transformer layers.
        dropout_rate (float): Dropout rate used in transformer layers.
        batch_norm (bool): Whether to apply batch normalization after each transformer layer.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                molecular_embedding_size: int,
                num_virtual_nodes: int,
                num_attention_heads: int,
                num_transformer_layers: int,
                dropout_rate: float,
                batch_norm: bool,
                device,
                **kwargs):
        super().__init__(atom_embedding_size, 
                         bond_embedding_size,
                         molecular_embedding_size,
                         device)
        # Initialize layers
        self.layers = ModuleList(
            [AttentionPoolGINEGPSLayer(atom_embedding_size,
                                       bond_embedding_size,
                                       molecular_embedding_size,
                                       num_virtual_nodes,
                                       num_attention_heads,
                                       dropout_rate,
                                       batch_norm,
                                       device) for _ in range(num_transformer_layers)])
        
        self.linear = Linear(molecular_embedding_size * num_transformer_layers,
                             molecular_embedding_size)

    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        hs = []
        for layer in self.layers: 
            h, x = layer(x, batch) # [num_atoms, atom_embedding_size]
            hs.append(h)
        return self.linear(torch.concat(hs, dim=1))