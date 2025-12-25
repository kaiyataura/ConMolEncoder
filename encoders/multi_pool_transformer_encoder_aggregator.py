from .encoder import EncoderAggregator
from aggregators.multi_pool_aggregator import MultiPoolAggregator
from torch.nn import Sequential, ModuleList, Linear, CELU, BatchNorm1d
from torch_geometric.nn import TransformerConv
from torch import device
import torch

class MultiPoolTransformerLayer(EncoderAggregator):
    """
    A layer for `AttentionPoolGINEGPSEncoderAggregator`.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        molecular_embedding_size (int): Size of output molecular embedding
        num_attention_heads (int): Number of attention heads to use
        dropout_rate (float): Dropout rate used in transformer layers.
        batch_norm (bool): Whether to apply batch normalization after each transformer layer.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                out_atom_embedding_size: int,
                molecular_embedding_size: int,
                num_attention_heads: int,
                dropout_rate: float,
                batch_norm: bool,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size,
                         bond_embedding_size,
                         molecular_embedding_size,
                         device)
        
        self.out_atom_embedding_size = out_atom_embedding_size
        
        self.batch_norm = batch_norm

        # Initialize transformer and `BatchNorm1d` layers
        self.tconv = TransformerConv(atom_embedding_size, 
                                     self.out_atom_embedding_size, 
                                     heads=num_attention_heads, 
                                     dropout=dropout_rate,
                                     edge_dim=bond_embedding_size)
        if self.batch_norm: self.norm = BatchNorm1d(atom_embedding_size)
        self.linear = Sequential(Linear(self.out_atom_embedding_size * num_attention_heads, self.out_atom_embedding_size),
                                 CELU())
        
        self.aggr = MultiPoolAggregator(self.out_atom_embedding_size,
                                        molecular_embedding_size,
                                        device)
        
    def forward(self, x, edge_index, edge_attr, batch):
        y = self.tconv(x, edge_index, edge_attr=edge_attr)
        y = self.linear(y)
        h = self.aggr(y, batch)
        if self.batch_norm: y = self.norm(y)
        return h, y

class MultiPoolTransformerEncoderAggregator(EncoderAggregator):
    """
    An encoder for molecules using `torch_geometric.nn.Transformeronv` layers. 
    Uses a `MultiPoolAggregator` layer on each transformer layer, concatenating 
    all aggregated embeddings.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        molecular_embedding_size (int): Size of output molecular embedding.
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
            [MultiPoolTransformerLayer(atom_embedding_size if i == 0 else atom_embedding_size // 2,
                                       bond_embedding_size,
                                       atom_embedding_size // 2,
                                       molecular_embedding_size,
                                       num_attention_heads,
                                       dropout_rate,
                                       batch_norm,
                                       device) for i in range(num_transformer_layers)])
        
        self.linear = Linear(molecular_embedding_size * num_transformer_layers,
                             molecular_embedding_size)

    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        hs = []
        for layer in self.layers: 
            h, x = layer(x, batch.edge_index, batch.edge_attr, batch.batch) # [num_atoms, atom_embedding_size]
            hs.append(h)
        return self.linear(torch.concat(hs, dim=1))