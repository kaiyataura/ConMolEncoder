import torch
from .evaluator import Evaluator
from torch.nn import Sequential, Linear, ReLU
from torch import device

class QM9Evaluator(Evaluator):   
    """
    MSE evaluator for values from QM9:
    - Homo Lumo Gap
    - Zero Point Vibrational Energy
    - Relative Internal Energy at 298.15K
    - Enthalpy at 298.15K
    - Free Energy at 298.15K
    - Heat Capavity at 298.15K
    - Atomization Energy at 298.15K
    - Atomization Enthalpy at 298.15K
    - Atomization Free Energy at 298.15K
    """ 
    def __init__(self, 
                 molecular_embedding_size: int, 
                 device: device,
                 **kwargs):
        super().__init__(device)
        self.label_size = 9
        self.linear = Sequential(Linear(molecular_embedding_size, molecular_embedding_size),
                                 ReLU(),
                                 Linear(molecular_embedding_size, molecular_embedding_size),
                                 ReLU(),
                                 Linear(molecular_embedding_size, self.label_size))
    
    def predict(self, embed):
        return self.linear(embed)
    
    def loss(self, pred, batch):
        # scale_num_atoms = torch.sqrt(torch.bincount(batch.batch).unsqueeze(-1)) # [batch_size, 1]
        gap =              torch.mean((pred[:,0] - batch.gap) ** 2)
        zpve =             torch.mean((pred[:,1] - batch.zpve) ** 2)
        energy =           torch.mean((pred[:,2] - batch.energy) ** 2)
        enthalpy =         torch.mean((pred[:,3] - batch.enthalpy) ** 2)
        free_energy =      torch.mean((pred[:,4] - batch.free_energy) ** 2)
        heat_cap =         torch.mean((pred[:,5] - batch.heat_cap) ** 2)
        atom_energy =      torch.mean((pred[:,6] - batch.atom_energy) ** 2)
        atom_enthalpy =    torch.mean((pred[:,7] - batch.atom_enthalpy) ** 2)
        atom_free_energy = torch.mean((pred[:,8] - batch.atom_free_energy) ** 2)
        total_loss = gap + zpve + energy + enthalpy + free_energy + heat_cap + atom_energy + atom_enthalpy + atom_free_energy
        return total_loss, {
            'qm9': total_loss,
            'gap': gap,
            'zpve': zpve,
            'energy': energy,
            'enthalpy': enthalpy,
            'free_energy': free_energy,
            'heat_cap': heat_cap,
            'atom_energy': atom_energy,
            'atom_enthalpy': atom_enthalpy,
            'atom_free_energy': atom_free_energy,
        }