"""
Compatibility shim for astra.tokenizers
"""

# Re-export pepinter's tokenizer classes
from pepinter.pepinter.tokenization_pepinter import ESMSeqTokenizer

__all__ = ['ESMSeqTokenizer']
