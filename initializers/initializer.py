from encoder_module import EncoderModule
from torch import device
from dataset import MoleculeBatch

class Initializer(EncoderModule):
    """
    A base encoding initializer module.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                 atom_embedding_size: int,
                 bond_embedding_size: int,
                 device: device):
        super().__init__()
        self.device = device
        self.out_atom_embedding_size = self.atom_embedding_size = atom_embedding_size
        self.out_bond_embedding_size = self.atom_embedding_size = bond_embedding_size
    
    def forward(self, batch: MoleculeBatch) -> MoleculeBatch | tuple[MoleculeBatch, float] | tuple[MoleculeBatch, float, dict[str, float]]:
        """
        Forward pass to initialize a batch for an encoder.
    
        Args:
            batch (dataset.MoleculeBatch): The batch to initialize.
        
        Returns:
            batch (dataset.MoleculeBatch): Initialized batch.
            loss (float, optional): Regularization loss to be added to final loss.
            display_loss (dict[str, float], optional): A dictionary containing other losses to display.
        """
        pass