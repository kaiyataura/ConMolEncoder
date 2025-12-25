from .evaluator import Evaluator
import torch
from torch.nn import Sequential, Linear, ReLU, BatchNorm1d, Parameter
from torch import device

class MergeVector(torch.nn.Module):
    def __init__(self, molecular_embedding_size):
        super().__init__()
        # this allows for fast computation of n (2 -> 2 -> 1) MLPs for each
        # dimension of the embeddings
        self.first_weights = Parameter(torch.randn(molecular_embedding_size, 2, 2))
        self.first_bias = Parameter(torch.randn(molecular_embedding_size, 2))
        self.second_weights = Parameter(torch.randn(molecular_embedding_size, 2, 1))
        self.second_bias = Parameter(torch.randn(molecular_embedding_size, 1))
        self.activation = ReLU()

    def forward(self, batch):
        # shape of batch is (B, molecular_embedding_size, 2)
        first_layer = torch.einsum("bni,nij->bnj", batch, self.first_weights) + self.first_bias
        first_layer = self.activation(first_layer)
        second_layer = torch.einsum("bni,nij->bnj", first_layer, self.second_weights) + self.second_bias
        second_layer = self.activation(second_layer).squeeze(-1)
        return second_layer

class PairDiffEvaluator(Evaluator): 
    """
    An evaluator that predicts pairwise differences in labels in the batch 
    using an MLP on the pairs of molecular embeddings, then uses MSE on 
    pairwise differences in ground truths.
    
    Args:
        batch_size (int): Batch size.
        molecular_embedding_size (int): Size of molecular embeddings.
        label_size (int): Size of label to predict.
        device (torch.device): Device to use.
    """ 
    def __init__(self, 
                 batch_size: int, 
                 molecular_embedding_size: int,
                 device: device,
                 **kwargs):
        super().__init__(device)
        # an MLP to merge individual dimensions of pairs of vectors,
        # size is very small (input 2 dimensions,
        #                     hidden 2 dimension,
        #                     output 1 dimension)
        self.label_size = 1
        self.batch_size = batch_size
        self.molecular_embedding_size = molecular_embedding_size
        self.merge_embeddings = MergeVector(molecular_embedding_size)
        self.indices = torch.combinations(torch.arange(batch_size, device=device), with_replacement=False)
        self.predictor = Sequential(Linear(molecular_embedding_size, molecular_embedding_size),
                                    BatchNorm1d(molecular_embedding_size),
                                    ReLU(),
                                    Linear(molecular_embedding_size, molecular_embedding_size),
                                    BatchNorm1d(molecular_embedding_size),
                                    ReLU(),
                                    Linear(molecular_embedding_size, molecular_embedding_size),
                                    BatchNorm1d(molecular_embedding_size),
                                    ReLU(),
                                    Linear(molecular_embedding_size, self.label_size))

    def predict(self, embed):
        # B = batch size
        # N = encoding size
        # the dimensions of the h is shape (B, N)
        # get all pairs of h, into a (B choose 2, N, 2)
        # caution: need to deal with last batch having non batch size if not divisble
        if embed.shape[0] != self.batch_size:
            temp_indices = torch.combinations(torch.arange(embed.shape[0], device=self.device), 
                                              with_replacement=False)
            h_pairs = embed[temp_indices] # (B choose 2, 2, N)
        else: h_pairs = embed[self.indices] # (B choose 2, 2, N)
        h_pairs = torch.transpose(h_pairs, 1, 2) # (B choose 2, N, 2)

        # next, call the merge on pairs of vectors
        merged = self.merge_embeddings(h_pairs) # (B choose 2, N)

        # finally, call the MLP to predict the necessary labels
        pred = self.predictor(merged) # (B choose 2, out_labels)
        return pred
    
    def loss(self, pred, batch):
        y = batch.energy

        y_pairs = y[self.indices] # (B choose 2, 2, predicted_label_size)
        y_pairs = torch.transpose(y_pairs, 1, 2) # (B choose 2, predicted_label_size, 2)

        # Find the differences in the values:
        difference_pairs = -torch.diff(y_pairs, dim=-1) # (B choose 2, predicted_label_size, 1)
        # The negative is here because it takes the second element and subtracts
        # from the first elem, changed for convention
        difference_pairs = difference_pairs.squeeze(-1) # (B choose 2, predicted_label_size)

        # Compute MSE
        loss = torch.mean((pred - difference_pairs) ** 2)
        # Be careful - future losses should be different than MSE because vectors
        # inherently have more influence than scalars via this MSE

        return loss