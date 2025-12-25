from .encoder import Encoder
from torch.nn import Sequential, ModuleList, CELU, BatchNorm1d, Linear
from torch_geometric.nn import TransformerConv
from torch import device

class TransformerLayer(Encoder):
    """
    A layer for `TransformerEncoder`.
    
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

        # Initialize transformer and `BatchNorm1d` layers
        self.tconv = TransformerConv(atom_embedding_size, 
                                     atom_embedding_size // num_attention_heads, 
                                     heads=num_attention_heads, 
                                     dropout=dropout_rate,
                                     edge_dim=bond_embedding_size)
        if self.batch_norm: self.norm = BatchNorm1d(atom_embedding_size)
        self.linear = Sequential(CELU(),
                                 Linear(atom_embedding_size, atom_embedding_size),
                                 CELU(),
                                 Linear(atom_embedding_size, atom_embedding_size))
        
    def forward(self, x, edge_index, edge_attr):
        y = self.tconv(x, edge_index, edge_attr) # [num_atoms, transformed_size]
        if self.batch_norm: y = self.norm(y)
        y = self.linear(y)
        return x + y

class TransformerEncoder(Encoder):
    """
    An encoder for molecules using `torch_geometric.nn.TransformerConv` layers.
    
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
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size, 
                         bond_embedding_size,
                         device)
        # Initialize layers
        self.layers = ModuleList(
            [TransformerLayer(atom_embedding_size, 
                              bond_embedding_size,
                              num_attention_heads,
                              dropout_rate,
                              batch_norm,
                              device) for _ in range(num_transformer_layers)])
        
    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        for layer in self.layers: 
            x = layer(x, batch.edge_index, batch.edge_attr) # [num_atoms, atom_embedding_size]
        return x