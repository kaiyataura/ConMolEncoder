from .encoder import Encoder, EncoderAggregator
from aggregators.multi_pool_aggregator import MultiPoolAggregator
from torch.nn import Sequential, ModuleList, Linear, CELU, BatchNorm1d, Parameter, ReLU
from torch_geometric.nn import TransformerConv, LayerNorm
from torch import device
import torch, math, torch_scatter, torch_geometric
from torch_geometric import utils

class GroupAttentionLayer(Encoder):
    """
    A layer for `GroupAttentionTransformerEncoderAggregator`.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        out_atom_embedding_size (int): Output size of atom (node) embeddings.
        num_groups (int): Number of groups to use in group attention.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                out_atom_embedding_size: int, 
                num_groups: int,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size,
                         bond_embedding_size,
                         device)
        self.num_groups = num_groups
        self.key_dim = atom_embedding_size
        self.out_atom_embedding_size = self.value_dim = out_atom_embedding_size
        self.query = Parameter(torch.randn(self.key_dim, num_groups))
        self.key_lin = Linear(atom_embedding_size, self.key_dim, bias=False)
        self.value_lin = Linear(atom_embedding_size, self.value_dim, bias=False)

    def forward(self, x, batch):
        key = self.key_lin(x) # [num_atoms, key_dim]
        value = self.value_lin(x) # [num_atoms, value_dim]
        score = (key @ self.query) / math.sqrt(self.key_dim) # [num_atoms, num_groups]
        col_score = utils.softmax(score, batch, dim=0) # [num_atoms, num_groups]
        row_score = torch.softmax(score, dim=1) # [num_atoms, num_groups]
        src = col_score.unsqueeze(2) * value.unsqueeze(1) # [num_atoms, num_groups, value_dim]
        group = torch_scatter.scatter_add(src, batch, 0) # [batch_size, num_groups, value_dim]
        y = torch.einsum('ng,ngv->nv', row_score, group[batch]) # [num_atoms, value_dim]
        return y, col_score, row_score
    
class GroupAttentionTransformerEncoderAggregator(Encoder):
    """
    An encoder for molecules using alternating `torch_geometric.nn.TransformerConv` 
    and GroupAttention layers.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        num_groups (int): Number of groups to use in group attention.
        num_attention_heads (int): Number of attention heads to use.
        num_transformer_layers (int): Number of transformer layers.
        dropout_rate (float): Dropout rate used in transformer layers.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                num_groups: int,
                num_attention_heads: int,
                num_transformer_layers: int,
                dropout_rate: float,
                device,
                **kwargs):
        super().__init__(atom_embedding_size, 
                         bond_embedding_size,
                         device)
        # Initialize layers
        hidden_size = atom_embedding_size
        self.num_transformer_layers = num_transformer_layers
        self.transformer_layers = ModuleList(
            [TransformerConv(atom_embedding_size if i == 0 else hidden_size,
                             hidden_size // num_attention_heads,
                             num_attention_heads,
                             dropout=dropout_rate,
                             edge_dim=bond_embedding_size) for i in range(num_transformer_layers)])
        self.group_layers = ModuleList(
            [GroupAttentionLayer(hidden_size,
                                 bond_embedding_size,
                                 hidden_size,
                                 num_groups,
                                 device) for _ in range(num_transformer_layers)])
        self.mlp_layers = ModuleList(
            [Sequential(Linear(hidden_size, hidden_size),
                        ReLU(),
                        Linear(hidden_size, hidden_size))
                        for _ in range(num_transformer_layers)])
        
        self.variance_target: float | None = None

    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        loss = 0
        for transformer_layer, mlp_layer, group_layer in zip(self.transformer_layers, self.mlp_layers, self.group_layers): 
            y = transformer_layer(x, batch.edge_index, batch.edge_attr) # [num_atoms, hidden_size * num_attention_heads]
            z, col_score, row_score = group_layer(y, batch.batch) # [num_atoms, hidden_size]
            x = x + mlp_layer(y) + z
            if self.variance_target is not None:
                v = row_score.var(1, unbiased=False)
                loss += ((v - self.variance_target) ** 2).mean()
        
        if self.variance_target is None: return x
        loss *= 10 / self.num_transformer_layers
        return x, loss, {'var_loss': loss}