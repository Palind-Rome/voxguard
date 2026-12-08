"""Stable detector IDs with lazy imports and explicit unavailable-model failures."""

from .base import BaseDetector

MODEL_IDS = ("mfcc_lcnn", "lfcc_lcnn", "rawnet2", "xlsr_aasist")


def build_model(model_id: str, **kwargs) -> BaseDetector:
    """Build an untrained architecture; loading checkpoints is a separate step."""
    if model_id in {"mfcc_lcnn", "lfcc_lcnn"}:
        from .lcnn import LCNN

        return LCNN(feature_type=model_id.split("_")[0], **kwargs)
    if model_id == "rawnet2":
        from .rawnet2 import RawNet2

        return RawNet2(**kwargs)
    if model_id == "xlsr_aasist":
        try:
            from .xlsr_aasist import XLSRAASIST
        except ModuleNotFoundError as exc:
            if exc.name != "voxguard.models.xlsr_aasist":
                raise
            raise NotImplementedError("XLS-R+AASIST is scheduled in issue #9.") from exc
        return XLSRAASIST(**kwargs)
    raise ValueError(f"Unknown model ID {model_id!r}. Choose from {MODEL_IDS}.")
