# context-budget

Fit the most useful information into an LLM's context window without simply cutting it off at the end.

You give it scored items (memories, documents, tool results), each available at up to four levels of detail, plus a token budget per zone. It fills each zone best-first. When an item doesn't fit at full detail, it tries the summary, then a one-line skeleton, then a bare reference, and only drops the item if none of those fit. Items placed as a skeleton or reference are flagged as *expandable*, so you can give the model an `expand(id)` tool and let it fetch the full text when it actually needs it.

It is pure Python with no dependencies.

## Why

The usual approach (sort by relevance, take items until the budget runs out) has two problems:

- **One long item crowds out ten short ones.** Losing some detail costs much less than losing items altogether. Twenty memories as one-liners usually beat three in full.
- **Kinds of context compete for space.** Without separate budgets, a large pasted document squeezes out the instructions the agent needs. Zones (procedural, episodic, semantic, workspace and so on) protect each kind of context, and with `spill=True` any budget a zone leaves unused goes to items that didn't fit their own zone.

## Usage

```python
from context_budget import Item, Level, allocate, pack, renderings_from_text

budgets = allocate(8000, {"procedural": 0.2, "episodic": 0.15, "semantic": 0.4, "workspace": 0.25})

items = [
    Item(
        id=m.id,
        zone="semantic",
        score=m.score,
        renderings=renderings_from_text(m.content, summary=m.summary, reference=f"[memory {m.id}]"),
    )
    for m in memories
]

result = pack(items, budgets)

prompt = result.render()     # <procedural>…</procedural> <semantic>…</semantic> …
result.expandable            # ids sent as skeleton or reference: offer an expand tool
result.dropped               # ids that did not fit at all
result.used, result.budgets  # tokens used against each zone's budget
```

- `allocate` splits a total across zones in proportion to the weights, and the budgets always add up exactly to the total.
- The token counter is pluggable. Pass `tokenizer=` your model's real tokenizer. The default estimate is four characters per token.
- `min_level` stops an item from ever being included at more detail than you allow.

## Origin

Extracted from Nexus, a private personal-agent project, where it packs memories from [agent-memory](https://github.com/MichaelHobden/agent-memory) into each prompt. The design (zone budgets, detail that degrades, expandable references) is mine. This standalone version was written with [Claude Code](https://claude.com/claude-code).

MIT licence.
