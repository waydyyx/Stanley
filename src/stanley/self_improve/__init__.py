"""Module d'auto-amélioration encadrée de Stanley."""

from .engine import (
    SelfImproveEngine,
    SelfImproveError,
    clear_pending_boot,
    clear_restart_request,
    is_restart_requested,
    request_restart,
)
from .policy import validate_rel_path

__all__ = [
    "SelfImproveEngine",
    "SelfImproveError",
    "clear_pending_boot",
    "clear_restart_request",
    "is_restart_requested",
    "request_restart",
    "validate_rel_path",
]
