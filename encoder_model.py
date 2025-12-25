from typing import overload
import torch
from torch import Tensor
from torch_geometric.data import Batch
from dataset import MoleculeBatch, MoleculeData

from initializers import Initializer
from encoders import Encoder, EncoderAggregator
from aggregators import Aggregator
from evaluators import Evaluator

class EncoderModel(torch.nn.Module):
    @overload
    def __init__(self, args,
                 initializer: type[Initializer] | None, 
                 encoder: type[Encoder], 
                 aggregator: type[Aggregator],
                 evaluator: type[Evaluator],): ...
    
    @overload
    def __init__(self, args,
                 initializer: type[Initializer] | None, 
                 encoder_aggregator: type[EncoderAggregator], 
                 evaluator: type[Evaluator]): ...
    
    def __init__(self, args,
                 initializer: type[Initializer] | None = None, 
                 encoder: type[Encoder] = None, 
                 encoder_aggregator: type[EncoderAggregator] = None, 
                 aggregator: type[Aggregator] = None,
                 evaluator: type[Evaluator] = None):
        super().__init__()
        self.args = args
        self.device = args["device"]
        if encoder is None and encoder_aggregator is None: 
            raise Exception("Encoder or EncoderAggregator must be defined")
        if aggregator is None and encoder_aggregator is None: 
            raise Exception("Aggregator or EncoderAggregator must be defined")
        if evaluator is None: 
            raise Exception("Evaluator must be defined")
        if initializer is None: self.initializer = None
        else:
            self.initializer = initializer(**args)
            # Allows for changing output sizes
            args['atom_embedding_size'] = self.initializer.out_atom_embedding_size
            args['bond_embedding_size'] = self.initializer.out_bond_embedding_size
        if encoder_aggregator is None:
            self.encoder = encoder(**args)
            # Allows for changing output sizes
            args['atom_embedding_size'] = self.encoder.out_atom_embedding_size
            args['bond_embedding_size'] = self.encoder.out_bond_embedding_size
            self.aggregator = aggregator(**args)
            self.encoder_aggregator = None
        else: 
            self.encoder, self.aggregator = None, None
            self.encoder_aggregator = encoder_aggregator(**args)
        self.evaluator = evaluator(**args)

    @torch.inference_mode()
    def encode(self, data: MoleculeBatch | MoleculeData) -> Tensor:
        if isinstance(data, Batch): return self._encode_batch(data)[0]
        return self._encode_batch(Batch.from_data_list([data]))[0].squeeze(0)
        
    @torch.inference_mode()
    def predict(self, data: MoleculeBatch | MoleculeData) -> Tensor:
        batch = data if isinstance(data, Batch) else MoleculeBatch.from_data_list([data])
        embed = self.encode(batch)
        return self.evaluator.predict(embed)

    def _encode_batch(self, batch: MoleculeBatch) -> tuple[Tensor, float, dict[str, float]]:
        loss, loss_dict = 0.0, {}

        if self.initializer is not None: 
            batch = self.initializer(batch)
            if isinstance(batch, tuple): 
                if len(batch) > 2: loss_dict = batch[2]
                batch, loss = batch[0], batch[1]

        if self.encoder_aggregator is None:
            x = self.encoder(batch)
            if isinstance(x, tuple):
                if len(x) > 2: loss_dict.update(x[2])
                x, loss = x[0], loss + x[1]
            x = self.aggregator(x, batch)
            if isinstance(x, tuple): 
                if len(x) > 2: loss_dict.update(x[2])
                x, loss = x[0], loss + x[1]
        else: 
            x = self.encoder_aggregator(batch)
            if isinstance(x, tuple): 
                if len(x) > 2: loss_dict.update(x[2])
                x, loss = x[0], loss + x[1]
        return x, loss, loss_dict

    def forward(self, batch: MoleculeBatch) -> tuple[float, dict[str, float]]:
        x, loss, loss_dict = self._encode_batch(batch)
        x = self.evaluator(x, batch)
        if isinstance(x, tuple):
            loss = loss + x[0]
            loss_dict.update(x[1])
        else: loss = loss + x
        return loss, loss_dict
    
    def fine_tune_with(self, evaluator: type[Evaluator]):
        self.evaluator = evaluator(**self.args).to(self.args['device'])
        return self
    
    @staticmethod
    def load_model(file_name: str, args: dict | None = None, device: str | None = None) -> 'EncoderModel':
        import initializers, encoders, aggregators, evaluators, models
        data = torch.load(file_name, map_location='cpu', weights_only=False)
        args = args or data['args']
        if device is not None: args['device'] = device

        initializer = data.get('initializer', None)
        encoder = data.get('encoder', None)
        encoder_aggregator = data.get('encoder_aggregator', None)
        aggregator = data.get('aggregator', None)
        evaluator = data.get('evaluator', None)

        model = EncoderModel(
            args               = args, 
            initializer        = initializer and getattr(initializers, initializer).with_args(**data.get('initializer_args', {})),
            encoder            = encoder and getattr(encoders, encoder).with_args(**data.get('encoder_args', {})),
            encoder_aggregator = encoder_aggregator and getattr(encoders, encoder_aggregator).with_args(**data.get('encoder_aggregator_args', {})),
            aggregator         = aggregator and getattr(aggregators, aggregator).with_args(**data.get('aggregator_args', {})),
            evaluator          = evaluator and getattr(evaluators, evaluator).with_args(**data.get('evaluator_args', {}) or {}),
        ) if 'model' not in data else getattr(models, data['model'])(args) # Temporary for older models

        model.to(args['device'])
        model.load_state_dict(data['model_state_dict'])
        return model