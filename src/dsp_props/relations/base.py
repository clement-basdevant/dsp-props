"""A metamorphic relation = a precondition, an input strategy and a check."""

from __future__ import annotations

from hypothesis import strategies as st


class Relation:
    """Base class of a metamorphic relation; subclasses set ``name`` and implement ``inputs`` and ``check``."""

    name: str = "relation"

    def applies(self, spec) -> bool:
        """Whether the relation is meaningful for the declared operator."""
        return True

    def long_max_n(self, spec, ceiling: int) -> int | None:
        """Longest input this relation draws in the long phase of the ``nightly`` profile.

        ``ceiling`` is the profile's (2^16). ``None`` leaves the relation out of the long
        phase: its inputs do not depend on ``max_n``, or its check costs O(N^2).
        """
        return ceiling

    def inputs(self, spec) -> st.SearchStrategy:
        """Strategy producing the inputs ``check`` consumes."""
        raise NotImplementedError

    def check(self, spec, inputs) -> None:
        """Raise ``AssertionError`` (or ``ToleranceError``) when violated."""
        raise NotImplementedError

    def __repr__(self):
        return f"<relation {self.name}>"
