#!/usr/bin/env python
"""
Compatibility script to load checkpoints trained with astra framework.
This script remaps astra module references to pepinter equivalents.
"""

import sys
import pickle
import io

class AstraCompatUnpickler(pickle.Unpickler):
    """Custom unpickler that remaps astra modules to pepinter"""

    def find_class(self, module, name):
        if module.startswith('astra'):
            if 'tokenizers' in module:
                module = 'pepinter.pepinter.tokenization_pepinter'
            elif 'base' in module or module == 'astra':
                module = 'pepinter.base'
            else:
                # Try pepinter as fallback
                module = module.replace('astra', 'pepinter')

        return super().find_class(module, name)

import torch
_original_load = torch.load

def patched_load(f, map_location=None, pickle_module=pickle, weights_only=False, **kwargs):
    if weights_only:
        return _original_load(f, map_location=map_location, weights_only=True, **kwargs)

    if isinstance(f, str):
        with open(f, 'rb') as opened_file:
            return torch.serialization._load(
                opened_file,
                map_location=map_location,
                pickle_module=type('', (), {'Unpickler': AstraCompatUnpickler})(),
                **kwargs
            )
    else:
        return torch.serialization._load(
            f,
            map_location=map_location,
            pickle_module=type('', (), {'Unpickler': AstraCompatUnpickler})(),
            **kwargs
        )

torch.load = patched_load

# Now import and run the main CLI
from pepinter.main import cli

if __name__ == "__main__":
    sys.exit(cli())
