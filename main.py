import os
from train import parse_args, main
from models import *

def model(args):
    # ----- Define model by parts -----
    model = EncoderModel(
        args=args,
        initializer=AIMNetEdgeInitializer,
        # encoder=GINEGPSEncoder,
        # aggregator=AttentionPoolAggregator,
        encoder_aggregator=FingergunV2EncoderAggregator,
        evaluator=FingergunV2Evaluator.with_args(chem_value='energy'),
    )

    # ----- Define model by name (define model in models.py) -----
    # model = AIMNet_GINEGPS_AttentionPool_Fingergun_Model(args)

    # ----- Fine tune pretrained model with a new evaluator -----
    # model = EncoderModel.load_model('saves/medfingergun.pt', args)
    # model.fine_tune_with(Evaluator)

    return model

# Limit GPUs during multi-GPU processing
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

# Original behavior
# main(parse_args(), AIMNet_GINEGPS_AttentionPool_Fingergun_Model)

# You can still add command line arguments
main(parse_args({
        'data_directory': 'data/aimnet/medium',
        'wandb': False,
        'preload': True,
        # 'device': 'multigpu'
    }), model)
