from .evaluator import Evaluator
from torch.nn import Sequential, Linear, ReLU
from torch import device
import torch

#FOOO_rces
class FoorcesEvaluator(Evaluator):
    def __init__(self, 
                 atom_embedding_size: int,
                 device: device,
                 **kwargs):
        super().__init__(device)
        self.atom_embeddings_to_forces = Sequential(
                                 Linear(atom_embedding_size, atom_embedding_size),
                                 ReLU(),
                                 Linear(atom_embedding_size, atom_embedding_size),
                                 ReLU(),
                                 Linear(atom_embedding_size, 1))
    
    def predict(self, embed):
        assert False, "not compatible"
        
    def forward(self, h, batch):
        pred = self.atom_embeddings_to_forces(batch.atom_embeddings)
        # target = torch.sign(batch.forces) * torch.nan_to_num(torch.log10(torch.abs(batch.forces)))
        # target = torch.sign(batch.forces) * torch.pow(torch.abs(batch.forces), 1/5)
        target = batch.forces
        forces_loss = torch.mean((pred - target) ** 2)
        return forces_loss, {"forces": forces_loss}
