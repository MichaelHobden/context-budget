"""Pack scored items into an LLM context window under per-zone token budgets.

Each item can be rendered at several levels of detail. The packer takes items
in score order and, when an item does not fit its zone at full detail, tries
progressively smaller renderings (summary, skeleton, reference) before giving
up on it. Items that only fit as a skeleton or reference are reported as
"expandable", so the model can ask for the full text with a tool call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum

Tokenizer = Callable[[str], int]


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: about four characters per token for English."""
    return max(1, len(text) // 4) if text else 0


class Level(IntEnum):
    """Levels of detail, from most to least. Lower value = more detail."""

    FULL = 0
    SUMMARY = 1
    SKELETON = 2
    REFERENCE = 3


@dataclass
class Item:
    """Something that may go into the context: a memory, a document, a tool result.

    ``renderings`` maps each available level to its text. Missing levels are
    skipped. ``score`` decides priority within a zone (higher goes first).
    """

    id: str
    zone: str
    score: float
    renderings: Mapping[Level, str]
    min_level: Level = Level.FULL  # most detailed level allowed for this item

    def levels(self) -> list[Level]:
        return sorted(lvl for lvl in self.renderings if lvl >= self.min_level)


@dataclass
class Placed:
    item_id: str
    level: Level
    text: str
    tokens: int


@dataclass
class PackResult:
    zones: dict[str, list[Placed]] = field(default_factory=dict)
    budgets: dict[str, int] = field(default_factory=dict)
    used: dict[str, int] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)

    @property
    def total_used(self) -> int:
        return sum(self.used.values())

    @property
    def expandable(self) -> list[str]:
        """Ids placed at skeleton or reference level, worth offering an expand tool for."""
        return [p.item_id for zone in self.zones.values() for p in zone if p.level >= Level.SKELETON]

    def levels(self) -> dict[str, Level]:
        return {p.item_id: p.level for zone in self.zones.values() for p in zone}

    def render(self, tag: Callable[[str], str] = lambda z: z) -> str:
        """Render zones as XML-style blocks, in budget order, skipping empty zones."""
        blocks = []
        for zone in self.budgets:
            placed = self.zones.get(zone, [])
            if placed:
                body = "\n".join(p.text for p in placed)
                blocks.append(f"<{tag(zone)}>\n{body}\n</{tag(zone)}>")
        return "\n\n".join(blocks)


def allocate(total_tokens: int, weights: Mapping[str, float]) -> dict[str, int]:
    """Split ``total_tokens`` across zones in proportion to ``weights``.

    Weights need not sum to 1; they are normalised. Rounding remainders go to
    the zones with the largest fractional parts, so the budgets always sum to
    exactly ``total_tokens``.
    """
    if total_tokens < 0:
        raise ValueError("total_tokens must be non-negative")
    if not weights or any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-empty and non-negative")
    s = sum(weights.values())
    if s == 0:
        raise ValueError("weights must not all be zero")
    exact = {z: total_tokens * w / s for z, w in weights.items()}
    budgets = {z: int(v) for z, v in exact.items()}
    remainder = total_tokens - sum(budgets.values())
    for z in sorted(exact, key=lambda z: exact[z] - budgets[z], reverse=True)[:remainder]:
        budgets[z] += 1
    return budgets


def _fit(item: Item, room: int, tokenizer: Tokenizer) -> Placed | None:
    for level in item.levels():
        text = item.renderings[level]
        tokens = tokenizer(text)
        if tokens <= room:
            return Placed(item.id, level, text, tokens)
    return None


def pack(
    items: Iterable[Item],
    budgets: Mapping[str, int],
    tokenizer: Tokenizer = estimate_tokens,
    spill: bool = True,
) -> PackResult:
    """Place items into zones, best score first, degrading detail to fit.

    With ``spill=True`` (default), tokens a zone does not use are pooled and
    offered, in a second pass, to items that did not fit their own zone.
    Items for zones with no budget are dropped.
    """
    result = PackResult(budgets=dict(budgets))
    result.zones = {z: [] for z in budgets}
    result.used = {z: 0 for z in budgets}

    ordered = sorted(items, key=lambda it: it.score, reverse=True)
    leftovers: list[Item] = []

    for item in ordered:
        if item.zone not in budgets:
            result.dropped.append(item.id)
            continue
        placed = _fit(item, budgets[item.zone] - result.used[item.zone], tokenizer)
        if placed is None:
            leftovers.append(item)
            continue
        result.zones[item.zone].append(placed)
        result.used[item.zone] += placed.tokens

    if spill and leftovers:
        pool = sum(budgets.values()) - result.total_used
        for item in leftovers:
            placed = _fit(item, pool, tokenizer)
            if placed is None:
                result.dropped.append(item.id)
                continue
            result.zones[item.zone].append(placed)
            result.used[item.zone] += placed.tokens
            pool -= placed.tokens
    else:
        result.dropped.extend(it.id for it in leftovers)

    return result


def renderings_from_text(
    full: str,
    summary: str | None = None,
    reference: str | None = None,
    skeleton_chars: int = 120,
) -> dict[Level, str]:
    """Build the usual four levels from a text and an optional summary.

    The skeleton is the summary (or full text) cut to its first sentence and
    ``skeleton_chars`` characters. The reference is a one-line pointer.
    """
    base = summary or full
    first = base.split(". ")[0].strip()
    skeleton = first if len(first) <= skeleton_chars else first[: skeleton_chars - 1].rstrip() + "…"
    out = {Level.FULL: full, Level.SKELETON: skeleton}
    if summary:
        out[Level.SUMMARY] = summary
    if reference:
        out[Level.REFERENCE] = reference
    return out
