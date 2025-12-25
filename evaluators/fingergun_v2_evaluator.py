from .evaluator import Evaluator
from .energy_evaluator import EnergyEvaluator
from .aimnet_evaluator import AIMNetEvaluator
from .qm9_evaluator import QM9Evaluator
from .fingerprint_evaluator import FingerprintEvaluator
from torch import device

# get it? cuz its AIMING(net) your FINGER(print) lawlllll
class FingergunV2Evaluator(Evaluator):
    def __init__(self, 
                 molecular_embedding_size: int, 
                 device: device,
                 chem_value: str = 'aim', # 'aim' or 'energy' or 'qm9'
                 **kwargs):
        super().__init__(device)
        self.chem_value = chem_value
        self.fingerprint_evaluator = FingerprintEvaluator(molecular_embedding_size, device, **kwargs)
        if chem_value == 'energy': self.aimnet_evaluator = EnergyEvaluator(molecular_embedding_size, device, **kwargs) 
        elif chem_value == 'qm9': self.aimnet_evaluator = QM9Evaluator(molecular_embedding_size, device, **kwargs) 
        else: self.aimnet_evaluator = AIMNetEvaluator(molecular_embedding_size, device, **kwargs) 
    
    def predict(self, embed):
        return self.aimnet_evaluator.predict(embed[1])
        
    def forward(self, h, batch):
        multi_h, att_h = h
        fingerprint_loss, fp_dict = self.fingerprint_evaluator(multi_h, batch)
        aim_loss, aim_dict = self.aimnet_evaluator(att_h, batch)
        loss_dict = {k: v * 0.1 for k, v in aim_dict.items()}
        loss_dict.update(fp_dict)
        return 0.1 * aim_loss + fingerprint_loss, loss_dict
