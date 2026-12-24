"""Environnement 3D partagé : moteur de scène, modes LAB / AR CAM / AR SCREEN."""

from .store import (
    MODES,
    PRIMITIVES,
    Scene3DError,
    SceneLibrary,
    SceneStore,
)
from .generation import (
    AdapterBackend,
    GeneratedModel,
    GenerationService,
    ProceduralBackend,
    reconstruct_image,
)

__all__ = [
    "MODES",
    "PRIMITIVES",
    "Scene3DError",
    "SceneLibrary",
    "SceneStore",
    "AdapterBackend",
    "GeneratedModel",
    "GenerationService",
    "ProceduralBackend",
    "reconstruct_image",
]
