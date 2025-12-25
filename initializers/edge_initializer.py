import torch
from torch import device
from torch_geometric import utils
from dataset import MoleculeBatch
from .initializer import Initializer

class EdgeInitializer(Initializer):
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
        super().__init__(None, 1, device)
        self.max_dist = max_dist
        self.max_edges = max_edges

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