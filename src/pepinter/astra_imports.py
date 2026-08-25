"""
Compatibility fix for loading checkpoints trained with astra framework.
Import this module before loading any checkpoints.
"""

import sys
import pepinter.base
import pepinter.pepinter.tokenization_pepinter

# Create fake astra modules by aliasing pepinter modules
sys.modules['astra'] = pepinter.base
sys.modules['astra.base'] = pepinter.base
sys.modules['astra.tokenizers'] = pepinter.pepinter.tokenization_pepinter

# Also ensure the tokenization module is accessible
sys.modules['astra.tokenizers.tokenization_pepinter'] = pepinter.pepinter.tokenization_pepinter
