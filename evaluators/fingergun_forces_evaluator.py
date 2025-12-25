
from .evaluator import Evaluator
from .aimnet_evaluator import AIMNetEvaluator
from .fingerprint_evaluator import FingerprintEvaluator
from .foorces_evaluator import FoorcesEvaluator
from torch.nn import Sequential, Linear, ReLU
from torch import device
import torch

# get it? cuz its AIMING(net) your FINGER(print) lawlllll
class FingergunForcesEvaluator(Evaluator):
    def __init__(self, 
                 molecular_embedding_size: int, 
                 atom_embedding_size: int,
                 device: device,
                 **kwargs):
        super().__init__(device)
        self.fingerprint_evaluator = FingerprintEvaluator(molecular_embedding_size, device, **kwargs)
        # label size is the only modifiable here
        self.aimnet_evaluator = AIMNetEvaluator(molecular_embedding_size, device, **kwargs) 
        # 1 energy, 3 dipole, 6 quadrupole = label size 10
        # self.atom_embeddings_to_forces = Sequential( # used for fingergun_forces 1 and 2
        #                          Linear(atom_embedding_size, atom_embedding_size),
        #                          ReLU(),
        #                          Linear(atom_embedding_size, atom_embedding_size),
        #                          ReLU(),
        #                          Linear(atom_embedding_size, 3))
        self.force_evaluator = FoorcesEvaluator(atom_embedding_size, device, **kwargs)
    
    def predict(self, embed):
        return self.aimnet_evaluator.predict(embed)
        
    def forward(self, h, batch):
        aim_loss, _ = self.aimnet_evaluator(h, batch)
        fingerprint_loss, _ = self.fingerprint_evaluator(h, batch)
        # forces_loss = torch.mean((self.atom_embeddings_to_forces(batch.atom_embeddings) - batch.forces) ** 2)
        forces_loss, _ = self.force_evaluator(h, batch)
        return aim_loss * 0.1 + forces_loss * 0.1 + fingerprint_loss, {"aim": aim_loss * 0.1, "forces": forces_loss * 0.1, "fingerprint": fingerprint_loss}
