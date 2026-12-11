"""Token-budgeted context packing with graceful loss of detail."""

from .core import (
    Item,
    Level,
    PackResult,
    Placed,
    allocate,
    estimate_tokens,
    pack,
    renderings_from_text,
)

__all__ = [
    "Item",
    "Level",
    "PackResult",
    "Placed",
    "allocate",
    "estimate_tokens",
    "pack",
    "renderings_from_text",
]

__version__ = "0.1.0"
