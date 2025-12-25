from encoder_module import EncoderModule
from torch import Tensor, device
from dataset import MoleculeBatch

class Aggregator(EncoderModule):
    """
    A base molecular encoding aggregator module.
    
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
        super().__init__()

        self.atom_embedding_size = atom_embedding_size
        self.molecular_embedding_size = molecular_embedding_size
        self.device = device

    def forward(self, x: Tensor, batch: MoleculeBatch) -> Tensor | tuple[Tensor, float] | tuple[Tensor, float, dict[str, float]]:
        """
        Forward pass to compute molecular embedding from a batch of atom embeddings.

        Args:
            x (torch.Tensor): Atom embeddings. [num_atoms, atom_embedding_size]
            batch (dataset.MoleculeBatch): Batch of molecular graphs with:
                - batch (torch.Tensor): Batch indices for each node. [num_atoms]

        Returns:
            embeddings (torch.Tensor): Molecular embeddings. [batch_size, molecular_embedding_size]
            loss (float, optional): Regularization loss to be added to final loss.
            display_loss (dict[str, float], optional): A dictionary containing other losses to display.
        """
        pass