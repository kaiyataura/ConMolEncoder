import torch
from .evaluator import Evaluator
from torch.nn import Sequential, Linear, ReLU
from torch import device

class ContrastiveEvaluator(Evaluator):   
    """
    An evaluator that predicts labels from the molecular embedding with a 
    MLP, then uses MSE with the energy.
    
    Args:
        molecular_embedding_size (int): Size of molecular embeddings.
        device (torch.device): Device to use.
    """ 
    def __init__(self,
                 device: device,
                 batch_size: int,
                 molecular_embedding_size: int,
                 **kwargs):
        super().__init__(device)
        fingerprint_size = 512
        self.batch_size = batch_size
        self.indices = torch.combinations(torch.arange(self.batch_size, device=device), with_replacement=False)
        self.margin = molecular_embedding_size # minimum distance that will be scaled by jaccard similarity
        
        # rationale: given a fingerprint_size, the jaccard similarity for the maximum (ignoring false positives)
        # is fingerprint - 1 / fingerprint_size. since the distance loss is multiplied by this similarity,
        # 1 / fingerprint_size is always a "safe" radius in which all points inside this radius should be
        # the same molecule
        # the reality is that this is probably a serious overestimate of the closest, but we're assuming
        # worst case bounds with best case inputs (all possible conformers of all chemicals, ever)
        # there's also the case where two molecule classes are the minimum distance, but their radius of acceptance overlap
        # but i'm gonna assume we don't have that in our dataset, just to make the code a little easier
        self.acceptable_radius = (1 / fingerprint_size) * self.margin

    # int64s only
    @staticmethod
    def bit_count(x: torch.Tensor):
        x = x - ((x >> 1) & 0x5555555555555555)
        x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
        return (x * 0x0101010101010101) >> 56

    # jaccard = tanimoto
    @staticmethod
    def jaccard(x: torch.Tensor, y: torch.Tensor):
        return ContrastiveEvaluator.bit_count(x & y).sum(-1) / ContrastiveEvaluator.bit_count(x | y).sum(-1)
    
    def forward(self, embed, batch):
        batch_size = len(batch)
        indices = self.indices 
        if batch_size != self.batch_size: 
            indices = torch.combinations(torch.arange(batch_size, device=self.device), with_replacement=False)
        
        smiles_pairs = batch.smiles[indices]
        same_molecule = smiles_pairs[:, 0] == smiles_pairs[:, 1]

        # [batch_size, 8] -> [2, pairs, 8]  -> [2, diff_pairs, 8] -> [diff_pairs, 8]
        fp1, fp2 = batch.fingerprint[indices][~same_molecule].unbind(1)
        difference_scores = 1 - self.jaccard(fp1, fp2)

        embed1, embed2 = embed[indices].unbind(1)
        distances = torch.sqrt(torch.sum((embed1 - embed2) ** 2, dim=1))
        diff_distances = distances[~same_molecule]
        same_distances = distances[same_molecule]
        diff_criteria = (self.margin * difference_scores - diff_distances)[torch.abs(self.margin * difference_scores - diff_distances) > self.acceptable_radius]
        same_criteria = same_distances[same_distances > self.acceptable_radius]

        diff_loss = torch.tensor(0.0, requires_grad=True) if diff_criteria.nelement() == 0 else torch.mean(0.5 * (diff_criteria ** 2) / 1000) # originally 10000
        same_loss = torch.tensor(0.0, requires_grad=True) if same_criteria.nelement() == 0 else torch.mean(0.5 * (same_criteria ** 2) / 1000) # originally 10000
        loss = same_loss + diff_loss
        return loss, {"contrastive_loss": loss, "same_loss": same_loss, "diff_loss": diff_loss}

    # this is only for qm9, where every single point is different
    # def forward(self, embed, batch):
    #     # print(batch)
    #     # input()
    #     indices = self.indices
    #     if batch.fingerprint.shape[0] != self.batch_size: # deals with last batch not being the size of batch_size
    #         size = batch.fingerprint.shape[0]
    #         indices = torch.combinations(torch.arange(size, device=self.device), with_replacement=False)
    #     fingerprint = (batch.fingerprint.unsqueeze(-1) & self.mask != 0).flatten(1)
    #     fp_pairs = fingerprint[indices]
    #     fp1, fp2 = fp_pairs[:, 0, :], fp_pairs[:, 1, :]
    #     difference_scores = 1 - self.jaccard(fp1, fp2)

    #     embed_pairs = embed[indices] # [B choose 2, 2, emb_size]
    #     embed1, embed2 = embed_pairs[:, 0, :], embed_pairs[:, 1, :]
    #     distances = torch.sqrt(torch.sum((embed1 - embed2)**2, dim=1))
    #     criteria = (self.margin * difference_scores - distances)[(self.margin * difference_scores - distances) > 0]
    #     if criteria.nelement() == 0:
    #         loss = torch.tensor(0.0, requires_grad=True)
    #     else:
    #         loss = torch.mean(0.5 * ((self.margin * difference_scores - distances)[(self.margin * difference_scores - distances) > 0] ** 2))
    #     return loss, {"contrastive_loss": loss}
