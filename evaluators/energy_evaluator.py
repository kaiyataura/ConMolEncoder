import torch
from .evaluator import Evaluator
from torch.nn import Sequential, Linear, ReLU
from torch import device

class EnergyEvaluator(Evaluator):   
    """
    An evaluator that predicts labels from the molecular embedding with a 
    MLP, then uses MSE with the energy.
    
    Args:
        molecular_embedding_size (int): Size of molecular embeddings.
        device (torch.device): Device to use.
    """ 
    def __init__(self, 
                 molecular_embedding_size: int, 
                 device: device,
                 **kwargs):
        super().__init__(device)
        self.label_size = 1
        self.linear = Sequential(Linear(molecular_embedding_size, molecular_embedding_size),
                                 ReLU(),
                                 Linear(molecular_embedding_size, molecular_embedding_size),
                                 ReLU(),
                                 Linear(molecular_embedding_size, 1))
    def predict(self, embed):
        return self.linear(embed).squeeze(1)
       
    def loss(self, pred, batch):
        loss = torch.mean((pred - batch.energy) ** 2)
        return loss
    
    def forward(self, embed, batch):
        energy_loss = self.loss(self.predict(embed), batch)
        return energy_loss, {"energy": energy_loss}
