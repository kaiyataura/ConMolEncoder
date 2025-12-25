from initializers import *
from encoders import *
from aggregators import *
from evaluators import *
from encoder_model import EncoderModel

class AIMNet_Transformer_MultiPool_PairDiff_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=TransformerEncoder, 
                         aggregator=MultiPoolAggregator, 
                         evaluator=PairDiffEvaluator)

class AIMNet_Transformer_MultiPool_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=TransformerEncoder, 
                         aggregator=MultiPoolAggregator, 
                         evaluator=EnergyEvaluator)

class AIMNet_TransformerGPS_MultiPool_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=TransformerGPSEncoder, 
                         aggregator=MultiPoolAggregator, 
                         evaluator=EnergyEvaluator)

class AIMNet_GINEGPS_MultiPool_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GINEGPSEncoder, 
                         aggregator=MultiPoolAggregator, 
                         evaluator=EnergyEvaluator)

class AIMNet_GINEGPS_AttentionPool_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GINEGPSEncoder, 
                         aggregator=AttentionPoolAggregator, 
                         evaluator=EnergyEvaluator)

class AIMNet_AttentionPoolGINEGPS_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder_aggregator=AttentionPoolGINEGPSEncoderAggregator,
                         evaluator=EnergyEvaluator)
        
class AIMNet_Simple_MultiPool_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=SimpleEncoder, 
                         aggregator=MultiPoolAggregator, 
                         evaluator=EnergyEvaluator)
        
class Simple_GINEGPS_MultiPool_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=SimpleEdgeInitializer, 
                         encoder=SimpleEncoder, 
                         aggregator=MultiPoolAggregator, 
                         evaluator=EnergyEvaluator)
        
class GINEGPS_MultiPool_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         encoder=SimpleEncoder, 
                         aggregator=MultiPoolAggregator, 
                         evaluator=EnergyEvaluator)
        
class MultiPoolTransformer_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         encoder_aggregator=MultiPoolTransformerEncoderAggregator, 
                         evaluator=EnergyEvaluator)
        
class AIMNet_MultiPoolTransformer_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder_aggregator=MultiPoolTransformerEncoderAggregator, 
                         evaluator=EnergyEvaluator)
        
class Simple_GroupAttentionTransformer_AIMNet_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=SimpleEdgeInitializer, 
                         encoder=GroupAttentionTransformerEncoderAggregator,
                         aggregator=MultiPoolAggregator,
                         evaluator=AIMNetEvaluator)
        
class AIMNet_GroupAttentionTransformer_AIMNet_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GroupAttentionTransformerEncoderAggregator,
                         aggregator=MultiPoolAggregator,
                         evaluator=AIMNetEvaluator)

class AIMNet_GINEGPS_AttentionPool_AIMNetEvaluator_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GINEGPSEncoder,
                         aggregator=AttentionPoolAggregator,
                         evaluator=AIMNetEvaluator)

class AIMNet_GINEGPS_MultiPool_AIMNetEvaluator_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GINEGPSEncoder,
                         aggregator=MultiPoolAggregator,
                         evaluator=AIMNetEvaluator)

class AIMNet_GINEGPS_AttentionPool_FingerprintEvaluator_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GINEGPSEncoder,
                         aggregator=AttentionPoolAggregator,
                         evaluator=FingerprintEvaluator)

class AIMNet_GINEGPS_AttentionPool_Fingergun_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GINEGPSEncoder,
                         aggregator=AttentionPoolAggregator,
                         evaluator=FingergunEvaluator)

class AIMNet_GINEGPS_AttentionPool_Contrastive_Model(EncoderModel):
    def __init__(self, args):
        super().__init__(args=args,
                         initializer=AIMNetEdgeInitializer, 
                         encoder=GINEGPSEncoder,
                         aggregator=AttentionPoolAggregator,
                         evaluator=ContrastiveEvaluator)