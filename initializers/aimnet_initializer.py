from os import path
from torch import jit, device
from torch_geometric import utils
from .initializer import Initializer
from .edge_initializer import EdgeInitializer
from .aimnet.models.aimnet2 import AIMNet2
from .aimnet import *

class AIMNetInitializer(Initializer):
    """
    Initializes node embeddings as AIMNet embeddings.
    
    Args:
        device (torch.device): Device to use.
    """
    def __init__(self, 
                 max_dist: float | None, 
                 max_edges: float | None,
                 device: device,
                 use_pretrained: bool = True,
                 **kwargs):
        super().__init__(256, 1, device)
        self.max_dist = max_dist
        self.max_edges = max_edges
        if use_pretrained: self.model = jit.load(path.join(path.dirname(__file__), 'aimnet_model.jpt'))
        else: self.model = AIMNet2({"nshifts_s": 16}, 16, False, 16, (None, None, None), 256, {})
        # params for AEV (use default), number of gaussian shift functions (16 from paper), do not use 2D features,
        # ncombv = default of number gaussian shifts, so 16
        # I think hidden should be 3 since they always talk about how 3 iterations is a golden number to get a lot of
        # necessary information
        self.model.to(device)
        self.edge_init = EdgeInitializer(max_dist, max_edges, device)

    def aimnet(self, batch):
        pad_coord, pad_mask = utils.to_dense_batch(batch.coord, batch.batch)
        pad_numbers, _ = utils.to_dense_batch(batch.numbers, batch.batch)
        # Run AIMNet encoder for atom embeddings
        out = self.model({'coord': pad_coord, 'numbers': pad_numbers, 'charge': batch.charge})
        AIMs = out['aim'] # [batch_size, n_atoms, aim_embedding=256]
        dist_matrices = out['d_ij'] # [batch_size, n_atoms, n_atoms]
        batch.x = AIMs[pad_mask]
        return dist_matrices, pad_mask

    def forward(self, batch):
        batch = batch.clone()
        self.aimnet(batch)
        return batch
    
class AIMNetEdgeInitializer(AIMNetInitializer):
    """
    Initializes node embeddings as AIMNet embeddings and edge embeddings as distances.
    
    Args:
        max_dist (float, optional): Maximum distance to include as an edge.
        max_edges (int, optional): Maximum number of edges in each molecule.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                 max_dist: float | None, 
                 max_edges: float | None,
                 device: device,
                 use_pretrained: bool = True,
                 **kwargs):
        super().__init__(max_dist, max_edges, device, use_pretrained)
        self.edge_init = EdgeInitializer(max_dist, max_edges, device)

    def forward(self, batch):
        batch = batch.clone()
        dist_matrices, pad_mask = self.aimnet(batch)
        return self.edge_init(batch, dist_matrices, pad_mask)
    