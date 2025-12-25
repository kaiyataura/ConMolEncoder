from torch import Tensor, device
from encoder_module import EncoderModule
from dataset import MoleculeBatch

class Evaluator(EncoderModule):
    """
    A base encoding evaluator module.
    """ 
    def __init__(self, device: device, **kwargs):
        super().__init__()
        self.device = device

    def predict(self, embed: Tensor) -> Tensor:
        """
        Predict the label given a batch of molecular embeddings.

        Args:
            embed (torch.Tensor): A batch of embeddings from an encoder. [batch_size, molecular_embedding_size]

        Returns:
            pred (torch.Tensor): A batch of predictions. [batch_size, label_size]
        """
        return embed
    
    def loss(self, pred: Tensor, batch: MoleculeBatch) -> float | tuple[float, dict[str, float]]: 
        """
        Calculate the loss given the prediction and label.

        Args:
            pred (torch.Tensor): A batch of predictions. [batch_size, label_size]
            batch (dataset.MoleculeBatch): A batch containing the label.

        Returns:
            loss (float): The loss of the prediction.
            display_loss (dict[str, float], optional): A dictionary containing other losses to display.
        """
        return 0.0

    def forward(self, embed: Tensor, batch: MoleculeBatch) -> float | tuple[float, dict[str, float]]:
        """
        Forward pass to compute loss from a batch of embeddings and ground truths.

        Args:
            embed (torch.Tensor): A batch of embeddings from an encoder. [batch_size, molecular_embedding_size]
            batch (dataset.MoleculeBatch): A batch containing the label.

        Returns:
            loss (float): The loss of the embedding.
            display_loss (dict[str, float], optional): A dictionary containing other losses to display.
        """
        return self.loss(self.predict(embed), batch)