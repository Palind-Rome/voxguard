"""Linear frequency cepstral coefficients covering the full 0-8 kHz input band."""

from .cepstral import CepstralExtractor


class LFCC(CepstralExtractor):
    """Uniformly spaced filters; a cepstral row is an index, not a frequency bin."""

    def __init__(self, **kwargs):
        super().__init__(scale="linear", **kwargs)
