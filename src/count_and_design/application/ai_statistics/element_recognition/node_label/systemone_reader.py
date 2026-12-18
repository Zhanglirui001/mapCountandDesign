"""Candidate-scoring Node-name reader for the Agent3 crop pass.

Every other reader in this package asks a vision model to *generate* a name.
This one turns the page's schedule rows into candidate answers and lets the
System One service score them, which removes the two failure modes that
matter for Node names:

- the answer can never be a misspelling, a merged quantity or an invented
  name, because only strings taken from the page table can come back;
- the crop is not read in isolation. The candidates are exactly the names
  that may legitimately appear on this page, so ``INV11A101-CBX-07`` competes
  against ``INV11A101-CBX-01`` in the same request instead of being the only
  name the model is looking for.

The explicit no-match candidate keeps the caller's contract: a crop that
prints none of the listed names yields an empty reading, which the pipeline
turns into its numbered placeholder plus a reviewable issue. A page whose
schedule table is empty has no candidates at all; it also stays unread rather
than inventing a name.

The request stays neutral about naming conventions on purpose. It states what
the crop is and what each option means, and asks only which listed result looks
most like the region's name; it never mentions token order, abbreviations,
prefixes, drawing orientation or any other rule for how these names are
written. Whatever the model decides therefore rests on the crop and the
candidate list, which keeps the reader usable on drawings whose naming scheme
this code has never seen.

A crop whose winner is barely ahead is asked once more (``SYSTEMONE_RETRY_BELOW``)
before the answer is accepted: measured on a real drawing, adding a few pixels
of surrounding drawing content to one narrow Node strip moved the decision
between the correct name and no-match, while a second sample of the same crop
resolved it. Confident decisions pay for one request only.

``AGENT3_NODE_NAME_PROVIDER`` selects this reader (``systemone``) or the
prompted vision provider selected by ``LLM_PROVIDER`` (``llm``, the default).
"""

from __future__ import annotations

from count_and_design.application.config import (
    Agent3RuntimeConfig,
    ConfigError,
    SystemOneNodeConfig,
    load_configuration,
)

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from count_and_design.application.ai.systemone import (
    SystemOneChoice,
    SystemOneClient,
    get_systemone_client,
)

from ..contracts import NodeStringTableRow

logger = logging.getLogger(__name__)


NODE_NAME_PROVIDERS = frozenset({"llm", "systemone"})

# What the crop is and how the page prints names. The criteria stay short
# descriptions of one candidate each; everything candidates have in common
# belongs here, so the shared text is scored once per request.
_NODE_NAME_STATE = (
    "This is a crop of one region of an engineering drawing. The crop "
    "includes the drawing content around that region."
)

_NODE_NAME_INSTRUCTIONS = (
    "Look at the region in this crop and choose the single listed result that "
    "looks most like the name of this region. If none of the listed results "
    "looks like the name printed in the crop, choose the no-match candidate."
)


def normalize_node_name_provider(value: str) -> str:
    """Return a validated reader name, rejecting anything unsupported."""

    selected = str(value).strip().lower()
    if selected not in NODE_NAME_PROVIDERS:
        raise ConfigError(
            f"Unsupported Node-name provider '{selected}'. "
            "Expected 'systemone' or 'llm'."
        )
    return selected


def node_name_provider(env_path: str | Path | None = None) -> str:
    """Return the configured Node-name reader: ``systemone`` or ``llm``."""

    if env_path is not None:
        load_configuration(env_path)
    return normalize_node_name_provider(
        Agent3RuntimeConfig.from_env().agent3_node_name_provider
    )


@dataclass(frozen=True)
class NodeNameDecision:
    """One crop read, including the distribution it was chosen from."""

    name: str
    confidence: float | None
    choice: str = ""
    candidates: tuple[str, ...] = ()
    probabilities: Mapping[str, float] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )


class SystemOneNodeNameReader:
    """Read one Node crop by scoring the page's schedule rows."""

    def __init__(
        self,
        client: SystemOneClient,
        *,
        config: SystemOneNodeConfig | None = None,
    ) -> None:
        self._client = client
        self._config = config if config is not None else client.config

    @property
    def client(self) -> SystemOneClient:
        return self._client

    @property
    def config(self) -> SystemOneNodeConfig:
        return self._config

    @classmethod
    def from_env(
        cls,
        env_path: str | Path | None = None,
    ) -> "SystemOneNodeNameReader":
        config = SystemOneNodeConfig.from_env(env_path)
        return cls(get_systemone_client(config), config=config)

    def read(
        self,
        image_bytes: bytes,
        table_rows: Sequence[NodeStringTableRow] = (),
        *,
        page_number: int | None = None,
        index: int | None = None,
    ) -> tuple[str, float | None]:
        """Return ``(name, confidence)`` for one crop.

        ``name`` is the exact schedule-table spelling, or an empty string when
        the crop matches none of the page's names (the caller keeps its
        numbered placeholder and reports the Node for manual review).
        """

        decision = self.decide(
            image_bytes,
            table_rows,
            page_number=page_number,
            index=index,
        )
        return decision.name, decision.confidence

    def decide(
        self,
        image_bytes: bytes,
        table_rows: Sequence[NodeStringTableRow] = (),
        *,
        page_number: int | None = None,
        index: int | None = None,
    ) -> NodeNameDecision:
        if not image_bytes:
            return NodeNameDecision("", None)
        candidates = self.candidate_names(table_rows)
        if not candidates:
            # No schedule rows means no answer the service could score; a
            # generated guess is exactly what this reader must not produce.
            logger.debug(
                "systemone: page=%s node=%s has no schedule candidates",
                page_number,
                index,
            )
            return NodeNameDecision("", None)

        chunks = self.chunks(candidates)
        answers = self._ask(image_bytes, chunks)
        if (
            self._config.retry_below > 0
            and self._winner(answers).confidence < self._config.retry_below
        ):
            # A crop whose winner is barely ahead is decided by framing noise
            # as much as by content (a wider crop makes "no name" more
            # plausible). One more sample settles it without paying for a
            # second decision on the confident majority. Samples are merged
            # per candidate batch, which is the only like-for-like comparison.
            logger.debug(
                "systemone: page=%s node=%s ambiguous decision (%.3f < %.3f); "
                "asking once more",
                page_number,
                index,
                self._winner(answers).confidence,
                self._config.retry_below,
            )
            answers = [
                self._winner(pair)
                for pair in zip(answers, self._ask(image_bytes, chunks))
            ]
        return self._resolve(
            answers,
            candidates=candidates,
            page_number=page_number,
            index=index,
        )

    def _ask(
        self,
        image_bytes: bytes,
        chunks: Sequence[tuple[str, ...]],
    ) -> list[SystemOneChoice]:
        """One decision per candidate batch, all about the same crop."""

        return [
            self._client.choose(
                _NODE_NAME_STATE,
                self.criteria(chunk),
                images=((image_bytes, "image/png"),),
                instructions=_NODE_NAME_INSTRUCTIONS,
            )
            for chunk in chunks
        ]

    @staticmethod
    def _winner(answers: Sequence[SystemOneChoice]) -> SystemOneChoice:
        """The most confident answer across batches and attempts."""

        return max(answers, key=lambda answer: answer.confidence)

    def candidate_names(
        self,
        table_rows: Sequence[NodeStringTableRow],
    ) -> tuple[str, ...]:
        """Schedule-row spellings offered to the service, in table order."""

        no_match = self._config.no_match_label.strip().casefold()
        names: list[str] = []
        seen: set[str] = set()
        for row in table_rows:
            name = str(getattr(row, "node", "")).strip()
            if not name or name in seen or name.casefold() == no_match:
                continue
            seen.add(name)
            names.append(name)
        return tuple(names)

    def chunks(self, candidates: Sequence[str]) -> list[tuple[str, ...]]:
        """Split candidates so one request stays inside the model context."""

        size = max(1, int(self._config.max_candidates))
        return [
            tuple(candidates[start : start + size])
            for start in range(0, len(candidates), size)
        ]

    def criteria(self, candidates: Sequence[str]) -> dict[str, str]:
        """Choice criteria: one listed name per candidate plus no-match.

        The description only restates the candidate. Naming conventions of
        the drawing are deliberately absent here and in the state/instructions:
        the decision must rest on the crop alone, so the reader is told what
        each option means and nothing about how such names are usually
        written.
        """

        criteria: dict[str, str] = {}
        for name in candidates:
            criteria[name] = f'the name of this region is "{name}"'
        criteria[self._config.no_match_label] = (
            "the crop does not show any of the listed names"
        )
        return criteria

    def _resolve(
        self,
        answers: Sequence[SystemOneChoice],
        *,
        candidates: tuple[str, ...],
        page_number: int | None,
        index: int | None,
    ) -> NodeNameDecision:
        no_match = self._config.no_match_label.strip()
        named = [answer for answer in answers if answer.choice.strip() != no_match]
        # A positive name from any batch outranks a no-match answer: batches
        # are conditioned on different candidate sets, and a batch that does
        # not contain the printed row can only answer no-match.
        best = self._winner(named if named else answers)
        offered = set(candidates)
        name = best.choice.strip() if named else ""
        if name and name not in offered:
            # The caller relies on "only a table row can come back". A server
            # that answers with something else (or another client's candidate)
            # must not put an unverified string into the Node name.
            logger.warning(
                "systemone: page=%s node=%s answered with an unlisted "
                "candidate %r; reading discarded",
                page_number,
                index,
                name,
            )
            name = ""
        if name and self._config.min_confidence > 0:
            if best.confidence < self._config.min_confidence:
                logger.debug(
                    "systemone: page=%s node=%s read %r below the %.3f "
                    "confidence floor",
                    page_number,
                    index,
                    name,
                    self._config.min_confidence,
                )
                name = ""
        logger.debug(
            "systemone: page=%s node=%s choice=%r confidence=%.4f "
            "candidates=%d",
            page_number,
            index,
            best.choice,
            best.confidence,
            len(candidates),
        )
        return NodeNameDecision(
            name=name,
            confidence=best.confidence,
            choice=best.choice,
            candidates=candidates,
            probabilities=dict(best.probabilities),
        )
