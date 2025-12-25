from encoder_module import EncoderModule
from torch import Tensor, device
from dataset import MoleculeBatch

class Encoder(EncoderModule):
    """
    A base molecular encoder module.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                device: device,
                **kwargs):
        super().__init__()
        self.out_atom_embedding_size = self.atom_embedding_size = atom_embedding_size
        self.out_bond_embedding_size = self.bond_embedding_size = bond_embedding_size
        self.device = device

    def forward(self, batch: MoleculeBatch) -> Tensor | tuple[Tensor, float] | tuple[Tensor, float, dict[str, float]]:
        """
        Forward pass to compute new atomic embedding from a batch of molecules.

        Args:
            batch (dataset.MoleculeBatch): Batch of molecular graphs with:
                - x (torch.Tensor): Atom features. [num_atoms, atom_embedding_size]
                - edge_index (torch.Tensor): Graph connectivity. [2, num_edges]
                - edge_attr (torch.Tensor): Bond features. [num_edges, bond_embedding_size]
                - batch (torch.Tensor): Batch indices for each node. [num_atoms]

        Returns:
            embeddings (torch.Tensor): New atomic embeddings. [num_atoms, atom_embedding_size]
            loss (float, optional): Regularization loss to be added to final loss.
            display_loss (dict[str, float], optional): A dictionary containing other losses to display.
        """
        pass

class EncoderAggregator(EncoderModule):
    """
    A base molecular encoder + aggregator module.
    
    Args:
        atom_embedding_size (int): Size of atom (node) embeddings.
        bond_embedding_size (int): Size of bond (edge) embeddings.
        molecular_embedding_size (int): Size of output molecular embedding.
        device (torch.device): Device to use.
    """
    def __init__(self, 
                atom_embedding_size: int, 
                bond_embedding_size: int,
                molecular_embedding_size: int,
                device: device,
                **kwargs):
        super().__init__()
        self.atom_embedding_size = atom_embedding_size
        self.bond_embedding_size = bond_embedding_size
        self.molecular_embedding_size = molecular_embedding_size
        self.device = device

    def forward(self, batch: MoleculeBatch) -> Tensor | tuple[Tensor, float] | tuple[Tensor, float, dict[str, float]]:
        """
        Forward pass to compute new atomic embedding from a batch of molecules.

        Args:
            batch (dataset.MoleculeBatch): Batch of molecular graphs with:
                - x (torch.Tensor): Atom features. [num_atoms, atom_embedding_size]
                - edge_index (torch.Tensor): Graph connectivity. [2, num_edges]
                - edge_attr (torch.Tensor): Bond features. [num_edges, bond_embedding_size]
                - batch (torch.Tensor): Batch indices for each node. [num_atoms]

        Returns:
            embeddings (torch.Tensor): Molecular embeddings. [batch_size, molecular_embedding_size]
            loss (float, optional): Regularization loss to be added to final loss.
            display_loss (dict[str, float], optional): A dictionary containing other losses to display.
        """
        pass