import torch
from .evaluator import Evaluator
from torch.nn import Sequential, Linear, ReLU
from torch import device

class AIMNetEvaluator(Evaluator):   
    """
    MSE evaluator as described by AIMNet2:
    1 * MSE energy (scaled by square root distance) +
    0.05 * MSE dipole +
    0.02 * MSE quadrupole
    (partial charges ignored, seems like a misprint on the paper?)
    (forces is atomic, we just ignore that for now)
    """ 
    def __init__(self, 
                 molecular_embedding_size: int, 
                 device: device,
                 **kwargs):
        super().__init__(device)
        self.label_size = 10
        self.linear = Sequential(Linear(molecular_embedding_size, molecular_embedding_size),
                                 ReLU(),
                                 Linear(molecular_embedding_size, molecular_embedding_size),
                                 ReLU(),
                                 Linear(molecular_embedding_size, self.label_size))
    
    def predict(self, embed):
        return self.linear(embed)
    
    def loss(self, pred, batch):
        scale_num_atoms = torch.sqrt(torch.bincount(batch.batch).unsqueeze(-1)) # [batch_size, 1]
        energy_loss = torch.mean(((pred[:,0] - batch.energy) ** 2) / scale_num_atoms) * 1 
        dipole_loss = torch.mean(((pred[:,1:4] - batch.dipole) ** 2)) * 0.05
        quadrupole_loss = torch.mean(((pred[:,4:10] - batch.quadrupole) ** 2)) * 0.02
        total_loss = energy_loss + dipole_loss + quadrupole_loss
        return total_loss, {'aim': total_loss}
        # return total_loss, {'energy':energy_loss, 'dipole':dipole_loss, 'quadrupole':quadrupole_loss}