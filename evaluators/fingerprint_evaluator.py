import torch
from .evaluator import Evaluator
from torch.nn import Sequential, Linear, ReLU, functional as F
from torch import device

class FingerprintEvaluator(Evaluator):
    def __init__(self, 
                 molecular_embedding_size: int, 
                 device: device,
                 **kwargs):
        super().__init__(device)
        self.label_size = 166
        self.mask = 2 ** torch.arange(31, -1, -1).to(device) # [1, 2, 4, ..., 2^31]
        self.linear = Sequential(Linear(molecular_embedding_size, molecular_embedding_size),
                                ReLU(),
                                Linear(molecular_embedding_size, molecular_embedding_size),
                                ReLU(),
                                Linear(molecular_embedding_size, self.label_size))
            
    def predict(self, embed):
        return self.linear(embed)

    def loss(self, pred, batch):
        y = (batch.fingerprint.unsqueeze(-1) & self.mask != 0).flatten(1).float()[:,:166]
        loss = F.binary_cross_entropy_with_logits(pred, y)
        return loss, {'fingerprint':loss}