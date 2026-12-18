"""pi0-3d-vla: a small, readable pi0-style 3D video VLA teaching project.

Public API
----------
ModelConfig / VAEConfig : architecture configuration
TinyCausalVAE           : compact causal 3D video VAE (sanity-check backend)
Pi0VideoVLA             : unified transformer with mask + instruction heads
SyntheticVideoDataset   : toy robot pick-and-place videos
"""

from .config import ModelConfig, VAEConfig
from .model import Pi0VideoVLA
from .vae import TinyCausalVAE
from .vocab import Vocab, toy_vocab

__all__ = [
    "ModelConfig",
    "VAEConfig",
    "TinyCausalVAE",
    "Pi0VideoVLA",
    "Vocab",
    "toy_vocab",
]

__version__ = "0.1.0"
