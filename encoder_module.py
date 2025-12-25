import torch
from typing import Self

class EncoderModule(torch.nn.Module):
    @classmethod
    def with_args(cls, **kwargs) -> type[Self]:
        kwargs = {**getattr(cls, "_with_args", {}), **kwargs}
        def __init__(self, *args, **new_kwargs):
            super(subclass, self).__init__(*args, **{**kwargs, **new_kwargs})
        subclass = type(cls.__name__, (cls,), {"__init__": __init__, "_with_args": kwargs})
        return subclass