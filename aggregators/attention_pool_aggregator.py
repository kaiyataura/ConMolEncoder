from .aggregator import Aggregator
import torch, math
from torch import Tensor, device
from torch.nn import Linear, Parameter
from torch_geometric.utils import softmax

class AttentionPoolAggregator(Aggregator):
    """
    Uses fully connected virtual nodes with graph attention to aggregate.
    
    Args:
        atom_embedding_size (int): Size of input atom (node) embeddings.
        molecular_embedding_size (int): Size of output molecular embedding.
        num_virtual_nodes (int): Number of virtual nodes.
        num_attention_heads (int): Number of attention heads to use.
        key_size (int): Attention key size. 
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                molecular_embedding_size: int,
                num_virtual_nodes: int,
                num_attention_heads: int,
                device: device,
                **kwargs):
        super().__init__(atom_embedding_size,
                         molecular_embedding_size,
                         device)
        assert molecular_embedding_size % (num_virtual_nodes * num_attention_heads) == 0, \
            "Embedding size must be divisible by num_virtual_nodes * num_attention_heads"
        self.num_virtual_nodes = num_virtual_nodes
        self.num_attention_heads = num_attention_heads
        self.value_size = molecular_embedding_size // (num_virtual_nodes * num_attention_heads)
        self.key_size = key_size = self.value_size
        self.query = Parameter(torch.randn(num_attention_heads, num_virtual_nodes, key_size))
        self.lin_key = Linear(atom_embedding_size, num_attention_heads * key_size)
        self.lin_value = Linear(atom_embedding_size, num_attention_heads * self.value_size)
        
    def forward(self, x, batch):
        batch = batch.batch
        key: Tensor = self.lin_key(x) # [num_atoms, num_attention_heads * key_size]
        key = key.view(-1, self.num_attention_heads, self.key_size) # [num_atoms, num_attention_head, key_size]
        key = key.permute(1, 2, 0) # [num_attention_head, key_size, num_atoms]

        value: Tensor = self.lin_value(x) # [num_atoms, num_attention_heads * value_size]
        value = value.view(-1, self.num_attention_heads, self.value_size) # [num_atoms, num_attention_heads, value_size]
        value = value.permute(1, 0, 2) # [num_attention_head, num_atoms, value_size]
        value = value.unsqueeze(1) # [num_attention_head, 1, num_atoms, value_size]
        
        score = (self.query @ key) / math.sqrt(self.key_size) # [num_attention_heads, num_virtual_nodes, num_atoms])
        score = softmax(score, batch, dim=2).unsqueeze(3) # [num_attention_heads, num_virtual_nodes, num_atoms, 1]

        embedding = score * value # [num_attention_heads, num_virtual_nodes, num_atoms, value_size]
        embedding = embedding.permute(2, 0, 1, 3) # [num_atoms, num_attention_heads, num_virtual_nodes, value_size]
        embedding = embedding.reshape(-1, self.molecular_embedding_size) # [num_atoms, molecular_embedding_size]

        out: Tensor = torch.zeros((batch.max() + 1, self.molecular_embedding_size), device=self.device) # [batch_size, molecular_embedding_size]
        out = out.scatter_add(0, batch.unsqueeze(1).expand(-1, self.molecular_embedding_size), embedding) # [batch_size, molecular_embedding_size]
        return out
