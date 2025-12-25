from .aggregator import Aggregator
from torch.nn import Linear
from torch import device
from torch_geometric.nn.aggr import MultiAggregation

class MultiPoolAggregator(Aggregator):
    """
    Uses a max, min, and mean pool with a linear layer to aggregate. 
    
    Args:
        atom_embedding_size (int): Size of input atom (node) embeddings.
        molecular_embedding_size (int): Size of output molecular embedding.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                molecular_embedding_size: int,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size,
                         molecular_embedding_size,
                         device)

        self.pool = MultiAggregation(['max', 'min', 'mean'])
        self.linear = Linear(3 * atom_embedding_size, molecular_embedding_size)
        
    def forward(self, x, batch):
        x = self.pool(x, batch.batch) # [batch_size, 3 * transformed_size]
        x = self.linear(x) # [batch_size, molecular_embedding_size]
        return x