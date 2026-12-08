"""Public entry points for trained-detector explanations."""

from .forensics import summarize_bands
from .gradcam import explain_lcnn
from .timeline import spoof_timeline

__all__ = ["explain_lcnn", "spoof_timeline", "summarize_bands"]
