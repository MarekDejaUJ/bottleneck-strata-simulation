"""Result type shared by every bound computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bounds:
    """An identification interval for one probability of causation.

    ``lower`` and ``upper`` are the endpoints; iteration yields ``lower`` and then
    ``upper``. ``method`` names the source of the interval: ``"exact LP"`` (sharp under
    the margins alone), ``"Tian-Pearl"``, ``"Li-Pearl Theorem k"`` (with the suffix
    ``"(as printed)"`` for Theorems 4 and 5), ``"sharp single-term (preservation)"``,
    ``"sharp single-term (replacement)"``, ``"Shu-Wang-Li Theorem 2"`` or a label
    beginning with ``"stratified"``, ``"bias-corrected stratified"`` or
    ``"honest stratified"``. ``lower_witness`` and ``upper_witness``, when present, are
    joint distributions of the choice and the potential outcomes, flattened in the order
    of :func:`ibstrata.bounds.margins.response_cells`, that attain the endpoints.
    """

    lower: float
    upper: float
    method: str
    lower_witness: np.ndarray | None = None
    upper_witness: np.ndarray | None = None

    @property
    def width(self) -> float:
        """Length of the interval, ``upper - lower``."""
        return self.upper - self.lower

    def contains(self, value: float, tol: float = 1e-9) -> bool:
        """True when ``value`` lies in the interval widened by ``tol`` on both sides."""
        return self.lower - tol <= value <= self.upper + tol

    def __iter__(self):
        yield self.lower
        yield self.upper

    def __repr__(self) -> str:
        return f"Bounds([{self.lower:.4f}, {self.upper:.4f}], method={self.method!r})"
