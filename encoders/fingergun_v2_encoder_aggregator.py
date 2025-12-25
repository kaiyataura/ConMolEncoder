from .encoder import Encoder, EncoderAggregator
from encoders.gine_gps_encoder import GINEGPSLayer
from aggregators import MultiPoolAggregator, AttentionPoolAggregator
from torch.nn import ModuleList, Linear
from torch import device
import torch

class FingergunV2EncoderLayer(Encoder):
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
                out_atom_embedding_size: int,
                num_attention_heads: int,
                dropout_rate: float,
                batch_norm: bool,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size,
                         bond_embedding_size,
                         device)
        
        self.gine_gps = GINEGPSLayer(atom_embedding_size,
                                     bond_embedding_size,
                                     num_attention_heads,
                                     dropout_rate,
                                     batch_norm,
                                     device)
        self.multi_linear = Linear(atom_embedding_size, out_atom_embedding_size)
        self.att_linear = Linear(atom_embedding_size, out_atom_embedding_size)

    def forward(self, x, batch):
        x = self.gine_gps(x, batch.edge_index, batch.edge_attr, batch.batch)
        multi_h = self.multi_linear(x)
        att_h = self.att_linear(x)
        return x, multi_h, att_h


class FingergunV2EncoderAggregator(EncoderAggregator):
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
                att_residual: bool = False,
                **kwargs):
        super().__init__(atom_embedding_size, 
                         bond_embedding_size,
                         molecular_embedding_size,
                         device)
        self.num_transformer_layers = num_transformer_layers
        intermediate_size = molecular_embedding_size
        self.att_residual = att_residual
        # Initialize layers
        self.layers = ModuleList(
            [FingergunV2EncoderLayer(atom_embedding_size,
                                     bond_embedding_size,
                                     intermediate_size,
                                     num_attention_heads,
                                     dropout_rate,
                                     batch_norm,
                                     device) for _ in range(num_transformer_layers)])
        
        self.multi_aggr = MultiPoolAggregator(intermediate_size, molecular_embedding_size, device)

        self.att_aggr = AttentionPoolAggregator(intermediate_size, 
                                                molecular_embedding_size, 
                                                num_virtual_nodes,
                                                num_attention_heads, 
                                                device)

    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        multi_ys, att_ys = [], []
        for layer in self.layers: 
            x, multi_y, att_y = layer(x, batch) # [num_atoms, atom_embedding_size]
            multi_ys.append(multi_y)
            att_ys.append(att_y)
        multi_y = torch.concat(multi_ys) # [num_atoms * num_transformer_layers, molecular_embedding_size]
        att_y = torch.concat(att_ys) # [num_atoms * num_transformer_layers, molecular_embedding_size]
        aggr_batch = batch.clone()
        aggr_batch.batch = batch.batch.repeat(self.num_transformer_layers)
        multi_h = self.multi_aggr(multi_y, aggr_batch)
        att_h = self.att_aggr(att_y, aggr_batch) # [batch_size, molecular_embedding_size]
        if self.att_residual: att_h = multi_h.detach() + att_h
        return (multi_h, att_h), 0.0