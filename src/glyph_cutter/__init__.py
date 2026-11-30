"""Cut square character crops out of scanned classical books."""

from . import layout
from .schema import Box, Detection, Line, PageLayout, Piece, Placement, Region, Token

__version__ = "0.2.0"

__all__ = [
    "Box",
    "Detection",
    "Line",
    "PageLayout",
    "Piece",
    "Placement",
    "Region",
    "Token",
    "__version__",
    "layout",
]
