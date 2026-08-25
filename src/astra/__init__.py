import sys
import types

# Re-export pepinter's base classes under astra namespace for compatibility
from pepinter.base import BaseLightningModule, MetricCollection
import pepinter.base
import pepinter.pepinter.tokenization_pepinter


sys.modules['astra.base'] = pepinter.base

astra_tokenizers = types.ModuleType('astra.tokenizers')
astra_tokenizers_esm = types.ModuleType('astra.tokenizers.esm')
astra_tokenizers_esm_tokenization = pepinter.pepinter.tokenization_pepinter


astra_tokenizers_esm.tokenization = astra_tokenizers_esm_tokenization
astra_tokenizers_esm.ESMSeqTokenizer = pepinter.pepinter.tokenization_pepinter.ESMSeqTokenizer
astra_tokenizers.esm = astra_tokenizers_esm
astra_tokenizers.ESMSeqTokenizer = pepinter.pepinter.tokenization_pepinter.ESMSeqTokenizer

sys.modules['astra.tokenizers'] = astra_tokenizers
sys.modules['astra.tokenizers.esm'] = astra_tokenizers_esm
sys.modules['astra.tokenizers.esm.tokenization'] = astra_tokenizers_esm_tokenization


tokenizers = astra_tokenizers
base = pepinter.base

esm_module = types.ModuleType('esm')
esm_models = types.ModuleType('esm.models')
esm_models_esmc = types.ModuleType('esm.models.esmc')


class DummyESMC:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise RuntimeError(
            "ESM model loading was called but esm package is not installed. "
            "Make sure load_from_esmc=False when loading checkpoint."
        )

esm_models_esmc.ESMC = DummyESMC
esm_models.esmc = esm_models_esmc
esm_module.models = esm_models

sys.modules['esm'] = esm_module
sys.modules['esm.models'] = esm_models
sys.modules['esm.models.esmc'] = esm_models_esmc

__all__ = ['BaseLightningModule', 'MetricCollection', 'tokenizers', 'base']
