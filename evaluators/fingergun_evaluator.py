from .evaluator import Evaluator
from .aimnet_evaluator import AIMNetEvaluator
from .fingerprint_evaluator import FingerprintEvaluator
from torch import device

# get it? cuz its AIMING(net) your FINGER(print) lawlllll
class FingergunEvaluator(Evaluator):
    def __init__(self, 
                 molecular_embedding_size: int, 
                 device: device,
                 **kwargs):
        super().__init__(device)
        self.fingerprint_evaluator = FingerprintEvaluator(molecular_embedding_size, device, **kwargs)
        # label size is the only modifiable here
        self.aimnet_evaluator = AIMNetEvaluator(molecular_embedding_size, device, **kwargs) 
        # 1 energy, 3 dipole, 6 quadrupole = label size 10
    
    def predict(self, embed):
        return self.aimnet_evaluator.predict(embed)
        
    def forward(self, h, batch):
        aim_loss, _ = self.aimnet_evaluator(h, batch)
        fingerprint_loss, _ = self.fingerprint_evaluator(h, batch)
        return aim_loss + fingerprint_loss, {"aim": aim_loss, "fingerprint": fingerprint_loss}
