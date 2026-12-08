"""Mel frequency cepstral coefficients using the shared cepstral pipeline."""

from .cepstral import CepstralExtractor


class MFCC(CepstralExtractor):
    """Mel-spaced triangular filterbank followed by log, DCT, and optional deltas."""

    def __init__(self, **kwargs):
        super().__init__(scale="mel", **kwargs)
