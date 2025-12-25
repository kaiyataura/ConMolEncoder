import torch
from torch.nn import Module, Embedding, Parameter, Sequential, Linear, CELU, ModuleList
from torch import device
from dataset import MoleculeBatch
from torch_geometric.nn import TransformerConv
import torch.nn.functional as F
from os import path
from torch import jit, device
from torch_geometric import utils

class EdgeInitializer(Module):
    """
    Initializes edge embeddings as distances.
    
    Args:
        max_dist (float, optional): Maximum distance to include as an edge.
        max_edges (int, optional): Maximum number of edges in each molecule.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                 max_dist: float | None, 
                 max_edges: float | None,
                 device: device,
                 **kwargs):
        super().__init__()
        self.max_dist = max_dist
        self.max_edges = max_edges
        self.device = device

    def forward(self, batch: MoleculeBatch, dist_matrices = None, pad_mask = None):
        batch = batch.clone()
        if dist_matrices is None:
            pad_coord, pad_mask = utils.to_dense_batch(batch.coord, batch.batch)
            diff = pad_coord[:, :, None, :] - pad_coord[:, None, :, :] # [batch_size, max_atoms, max_atoms, 3]
            dist_matrices = torch.norm(diff, dim=-1) # [batch_size, max_atoms, max_atoms]
        batch_size, max_atoms = pad_mask.shape

        # Mask to keep only non-pad distances
        mask = pad_mask.unsqueeze(1) & pad_mask.unsqueeze(2)
        # Mask to remove self-edges
        mask &= ~torch.eye(max_atoms, dtype=bool, device=self.device).unsqueeze(0)
        # Mask to remove edges with distance > `max_dist`
        if self.max_dist is not None: mask &= (dist_matrices <= self.max_dist) # [batch_size, max_atoms, max_atoms]
        # Mask to keep the smallest `max_edges` edges
        if self.max_edges is not None and self.max_edges < max_atoms:
            dist_matrices[~mask] = torch.nan # [batch_size, max_atoms, max_atoms]
            _, top_indices = torch.topk(dist_matrices[pad_mask], dim=1, k=self.max_edges, largest=False)
            temp = torch.zeros_like(dist_matrices, dtype=bool)
            temp[batch.batch.unsqueeze(1), 
                torch.arange(max_atoms, device=self.device).unsqueeze(0).expand(batch_size, -1)[pad_mask].unsqueeze(1), 
                top_indices] = True
            mask &= temp

        # Edges indices from `src` to `dst`
        batch_idx, src, dst = mask.nonzero(as_tuple=True)
        # `Batch` edge indices start from cumulative sum of # atoms in batch
        offset = batch.ptr[batch_idx]
        weights = dist_matrices[batch_idx, src, dst]

        # Set edge embeddings
        batch.edge_index = torch.stack([src + offset, dst + offset])
        batch.edge_attr = weights.unsqueeze(1)
        batch.edge_batch = batch_idx
        return batch

class AIMNetInitializer(Module):
    """
    Initializes node embeddings as AIMNet embeddings and edge embeddings as distances.
    
    Args:
        max_dist (float, optional): Maximum distance to include as an edge.
        max_edges (int, optional): Maximum number of edges in each molecule.
        device (torch.device): Device to use.
    """
    def __init__(self, device: device, **kwargs):
        self.out_atom_embedding_size = 256
        super().__init__()
        self.model = jit.load('initializers/aimnet_model.jpt')
        self.model.to(device)
        self.device = device

    def forward(self, batch):
        batch = batch.clone()
        pad_coord, pad_mask = utils.to_dense_batch(batch.coord, batch.batch)
        pad_numbers, _ = utils.to_dense_batch(batch.numbers, batch.batch)

        # Run AIMNet encoder for atom embeddings
        out = self.model({'coord': pad_coord, 'numbers': pad_numbers, 'charge': batch.charge})
        AIMs = out['aim'] # [batch_size, n_atoms, aim_embedding=256]
        dist_matrices = out['d_ij'] # [batch_size, n_atoms, n_atoms]
        batch.x = AIMs[pad_mask] # [batch_size, aim_embedding=256]
        return batch, dist_matrices, pad_mask

class MaskedInitializer(Module):
    def __init__(self, 
                 atom_embedding_size: int,
                 select_prob: float,
                 mask_prob: float,
                 replace_prob: float,
                 device,
                 **kwargs):
        super().__init__()
        self.atom_embedding_size = atom_embedding_size
        self.device = device
        self.select_prob = select_prob
        self.mask_prob = mask_prob * select_prob
        self.replace_prob = replace_prob * select_prob
        # Unique atomic numbers: 1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53
        self.group_embedding = Embedding(6, atom_embedding_size // 2)
        self.period_embedding = Embedding(5, atom_embedding_size // 2)

        element_data = {1:(0,0), 5:(1,1), 6:(2,1), 7:(3,1), 8:(4,1), 9:(5,1), 14:(2,2), 15:(3,2), 16:(4,2), 17:(5,2), 33:(3,3), 34:(4,3), 35:(5,3), 53:(5,3)}

        self.elements = torch.tensor(list(element_data.keys()), device=self.device)
        self.element2group = torch.full((54,), -1, device=self.device)
        self.element2period = torch.full((54,), -1, device=self.device)
        for k, (g,p) in element_data.items():
            self.element2group[k] = g
            self.element2period[k] = p

        self.mask_embedding = Parameter(torch.randn(atom_embedding_size))

    def embed(self, numbers):
        group_embed = self.group_embedding(self.element2group[numbers.int()]) # [num_atoms, atom_embedding_size // 2]
        period_embed = self.period_embedding(self.element2period[numbers.int()]) # [num_atoms, atom_embedding_size // 2]
        return torch.concat([group_embed, period_embed], dim=1) # [num_atoms, atom_embedding_size]

    def forward(self, batch: MoleculeBatch):
        batch = batch.clone()
        batch.group = self.element2group[batch.numbers.int()]
        batch.period = self.element2period[batch.numbers.int()]
        batch.x = self.embed(batch.numbers)

        rand = torch.rand(size=batch.numbers.shape, device=self.device)
        mask_mask = rand < self.mask_prob
        replace_mask = ~mask_mask & (rand < self.mask_prob + self.replace_prob)
    
        batch.x[mask_mask] = self.mask_embedding
        batch.x[replace_mask] = self.embed(self.elements[torch.randint(len(self.elements), size=(replace_mask.sum(),), device=self.device)])

        return batch, rand < self.select_prob

class VirtualNodeInitializer(Module):
    def __init__(self, device: device, **kwargs):
        super().__init__()
        self.device = device

    def forward(self, batch: MoleculeBatch, molecular_embedding):
        batch = batch.clone()
        batch.edge_index = batch.edge_index + batch.edge_batch.unsqueeze(0) # [2, num_edges]        
        virt_src = batch.ptr[1:][batch.batch] + batch.batch
        virt_dest = torch.arange(batch.num_atoms, device=self.device) + batch.batch

        virt_edges = torch.stack([virt_src, virt_dest], dim=0)
        batch.edge_index = torch.concat([batch.edge_index, virt_edges, virt_edges[[1,0]]], dim=1)
        batch.edge_batch = torch.concat([batch.edge_batch, batch.batch, batch.batch], dim=0)
        batch.edge_attr = torch.concat([batch.edge_attr, torch.zeros(2 * batch.num_atoms, batch.edge_attr.shape[1], device=self.device)], dim=0)

        batch.x = torch.concat([batch.x, molecular_embedding], dim=0)
        batch.batch = torch.concat([batch.batch, torch.arange(batch.batch_size, device=self.device)], dim=0)
        return batch

class TransformerLayer(Module):
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                out_atom_embedding_size: int, 
                num_attention_heads: int,
                dropout_rate: float,
                device: device,
                **kwargs):
        super().__init__()
        self.device = device
        # Initialize transformer and `BatchNorm1d` layers
        self.tconv = TransformerConv(atom_embedding_size, 
                                     out_atom_embedding_size // num_attention_heads, 
                                     heads=num_attention_heads, 
                                     dropout=dropout_rate,
                                     edge_dim=bond_embedding_size)
        self.linear = Sequential(CELU(),
                                 Linear(out_atom_embedding_size, out_atom_embedding_size),
                                 CELU(),
                                 Linear(out_atom_embedding_size, out_atom_embedding_size))
        
    def forward(self, x, edge_index, edge_attr):
        y = self.tconv(x, edge_index, edge_attr) # [num_atoms, transformed_size]
        y = self.linear(y)
        return y

class Transformer(Module):
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                num_attention_heads: int,
                num_transformer_layers: int,
                dropout_rate: float,
                device: device,
                **kwargs):
        super().__init__()
        self.device = device
        # Initialize layers
        self.layers = ModuleList(
            [TransformerLayer(atom_embedding_size if i == 0 else 2 * atom_embedding_size, 
                              bond_embedding_size,
                              atom_embedding_size,
                              num_attention_heads,
                              dropout_rate,
                              device) for i in range(num_transformer_layers)])
        
    def forward(self, batch):
        x = batch.x # [num_atoms, atom_embedding_size]
        for i, layer in enumerate(self.layers): 
            y = x if i == 0 else torch.concat([x, batch.x], dim=1)
            y = layer(y, batch.edge_index, batch.edge_attr) # [num_atoms, atom_embedding_size]
            x = y if i == 0 else x + y
        return x

class Encoder(Module):
    def __init__(self,
                 num_attention_heads: int,
                 num_transformer_layers: int,
                 dropout_rate: float,
                 device: device,
                 **kwargs):
        super().__init__()
        self.aimnet_init = AIMNetInitializer(device)
        self.virtual_init = VirtualNodeInitializer(device)
        self.molecular_embedding = Parameter(torch.randn(self.aimnet_init.out_atom_embedding_size))
        self.transformer = Transformer(256, 1,
                                       num_attention_heads,
                                       num_transformer_layers,
                                       dropout_rate,
                                       device)
        self.out_atom_embedding_size = 256
        self.out_bond_embedding_size = 1
    
    def forward(self, batch: MoleculeBatch):
        batch, dists, mask = self.aimnet_init(batch)
        mol_embed = self.molecular_embedding.unsqueeze(0).repeat(batch.batch_size, 1) # [batch_size, atom_embedding_size]
        batch = self.virtual_init(batch, mol_embed)
        x = self.transformer(batch)
        return x[batch.num_atoms:]
        
class Decoder(Module):
    def __init__(self,
                 atom_embedding_size: int,
                 bond_embedding_size: int,
                 num_attention_heads: int,
                 num_transformer_layers: int,
                 dropout_rate: float,
                 device: device,
                 **kwargs):
        super().__init__()
        self.mask_init = MaskedInitializer(atom_embedding_size, 
                                           0.15, 0.8, 0.1, 
                                           device)
        self.virtual_init = VirtualNodeInitializer(device)
        self.transformer = Transformer(atom_embedding_size,
                                       bond_embedding_size,
                                       num_attention_heads,
                                       num_transformer_layers,
                                       dropout_rate,
                                       device)
        self.group_mlp = Sequential(
            Linear(atom_embedding_size, atom_embedding_size),
            CELU(),
            Linear(atom_embedding_size, 6)
        )
        self.period_mlp = Sequential(
            Linear(atom_embedding_size, atom_embedding_size),
            CELU(),
            Linear(atom_embedding_size, 5)
        )

    def forward(self, molecular_embedding, batch):
        batch, mask = self.mask_init(batch)
        batch = self.virtual_init(batch, molecular_embedding)
        x = self.transformer(batch)[:batch.num_atoms][mask]
        group_loss = F.cross_entropy(self.group_mlp(x), batch.group[mask])
        period_loss = F.cross_entropy(self.period_mlp(x), batch.period[mask])
        return group_loss + period_loss, {'group': group_loss, 'period': period_loss}


class AutoencoderModel(Module):
    def __init__(self, args):
        super().__init__()
        self.edge_init = EdgeInitializer(**args)
        self.encoder = Encoder(**args)
        self.decoder = Decoder(**args)

    def forward(self, batch):
        batch = self.edge_init(batch)
        return self.decoder(self.encoder(batch), batch)
    
    @torch.inference_mode()
    def encode(self, batch):
        batch = self.edge_init(batch)
        return self.encoder(batch)
        
if __name__ == '__main__':
    from model import EncoderModel
    from dataset import *
    torch.inference_mode()

    dataset = MoleculeDataset('data/aimnet/ethane')
    batch = MoleculeBatch.from_data_list([dataset[i] for i in range(3)])
    model = EncoderModel.load_model('models/autoencoder_1.pt')
    print(model(batch))


# import math
# import typing
# from typing import Optional, Tuple, Union

# import torch
# import torch.nn.functional as F
# from torch import Tensor

# from torch_geometric.nn.conv import MessagePassing
# from torch_geometric.nn.dense.linear import Linear
# from torch_geometric.typing import (
#     Adj,
#     NoneType,
#     OptTensor,
#     PairTensor,
#     SparseTensor,
# )
# from torch_geometric.utils import softmax

# class EncoderTransformerConv(MessagePassing):
#     def __init__(self, 
#                  atom_embedding_size: int, 
#                  bond_embedding_size: int,
#                  num_heads: int, 
#                  dropout: float,
#                  device: device):
#         super().__init__(aggr='add', node_dim=0)
#         if atom_embedding_size % num_heads != 0: 
#             raise Exception('Atom embedding size must be divisible by the number of heads')
#         self.atom_embedding_size = atom_embedding_size
#         self.bond_embedding_size = bond_embedding_size
#         self.num_heads = num_heads
#         self.dropout = dropout
#         self.device = device
#         self.key_dim = atom_embedding_size // num_heads
#         self.value_dim = atom_embedding_size // num_heads

#         self.lin_key = Linear(atom_embedding_size, self.key_dim * num_heads, bias=False)
#         self.lin_query = Linear(atom_embedding_size, self.key_dim * num_heads, bias=False)
#         self.lin_value = Linear(atom_embedding_size, self.value_dim * num_heads, bias=False)
#         self.lin_edge = Linear(bond_embedding_size, self.key_dim * num_heads, bias=False)
#         self.lin_skip = Linear(atom_embedding_size, self.value_dim * num_heads)

#     def forward(self, 
#                 x_node: Tensor, # [num_atoms, atom_embedding_size]
#                 x_charge: Tensor, # [batch_size, atom_embedding_size]
#                 x_molecule: Tensor, # [batch_size, atom_embedding_size]
#                 edge_index: Tensor, # [2, num_edges] 
#                 edge_attr: Tensor, # [num_edges, bond_embedding_size]
#                 batch: Tensor, # [num_atoms]
#                 ):
#         batch_size = x_charge.shape[0]
#         x = torch.concat([x_node, x_charge, x_molecule], dim=0)

#         query = self.lin_query(x).view(-1, self.num_heads, self.key_dim)
#         key = self.lin_key(x).view(-1, self.num_heads, self.key_dim)
#         value = self.lin_value(x).view(-1, self.num_heads, self.value_dim)

#         query_node = query[:x_node.shape[0]] # [num_atoms, num_heads, key_dim]
#         key_node = key[:x_node.shape[0]] # [num_atoms, num_heads, key_dim]
#         value_node = value[:x_node.shape[0]] # [num_atoms, num_heads, key_dim]

#         query_virt = query[x_node.shape[0]:][batch] # [num_atoms, num_heads, key_dim]
#         key_virt = key[x_node.shape[0]:][batch] # [num_atoms, num_heads, key_dim]
#         value_virt = value[x_node.shape[0]:][batch] # [num_atoms, num_heads, value_dim]

#         out = self.propagate(edge_index, 
#                              query=query_node, 
#                              key=key_node, 
#                              value=value_node,
#                              key_virt=key_virt,
#                              value_virt=value_virt,
#                              edge_attr=edge_attr)

#         out = out.view(-1, H * C)

#         x_r = self.lin_skip(x)
#         out = out + x_r

#         return out

#     def message(self, 
#                 query_i: Tensor, # [num_edges, num_heads, key_dim]
#                 key_j: Tensor, # [num_edges, num_heads, key_dim]
#                 value_j: Tensor, # [num_edges, num_heads, value_dim]
#                 key_virt: Tensor, # [num_atoms, num_heads, key_dim]
#                 value_virt: Tensor, # [num_atoms, num_heads, value_dim]
#                 edge_attr: Tensor, # [num_edges, num_heads, key_dim]
#                 index: Tensor, # [num_edges]
#                 ptr: OptTensor,
#                 size_i: Optional[int]) -> Tensor:

#         edge_key = self.lin_edge(edge_attr).view(-1, self.num_heads, self.key_dim)
#         key_j = key_j + edge_key


#         alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(self.out_channels)
#         alpha = softmax(alpha, index, ptr, size_i)
#         alpha = F.dropout(alpha, p=self.dropout, training=self.training)

#         out = value_j + edge_key

#         out = out * alpha.view(-1, self.heads, 1)
#         return out