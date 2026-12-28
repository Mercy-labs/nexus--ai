"""
NEXUS — Autonomous AI Research and Development Platform.

Top-level package identity and version metadata.
"""

from __future__ import annotations

__project__ = "NEXUS"
__version__ = "0.1.0"
__description__ = "An autonomous AI research and development platform"
__author__ = "Mercy-labs"

VERSION: tuple[int, int, int] = (0, 1, 0)

__all__ = [
    "__project__",
    "__version__",
    "__description__",
    "__author__",
    "VERSION",
]