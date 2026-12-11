import pytest

from context_budget import Item, Level, allocate, estimate_tokens, pack, renderings_from_text


def words(n: int) -> str:
    # 4 chars per token with the default estimator: "abc " is one token
    return "abc " * n


def item(id, zone="semantic", score=1.0, full=10, summary=None, skeleton=None, reference=None, **kw):
    r = {Level.FULL: words(full)}
    if summary is not None:
        r[Level.SUMMARY] = words(summary)
    if skeleton is not None:
        r[Level.SKELETON] = words(skeleton)
    if reference is not None:
        r[Level.REFERENCE] = words(reference)
    return Item(id=id, zone=zone, score=score, renderings=r, **kw)


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens(words(10)) == 10


class TestAllocate:
    def test_sums_exactly(self):
        b = allocate(1001, {"a": 1, "b": 1, "c": 1})
        assert sum(b.values()) == 1001
        assert sorted(b.values()) == [333, 334, 334]

    def test_normalises_weights(self):
        assert allocate(100, {"a": 2, "b": 6}) == {"a": 25, "b": 75}

    @pytest.mark.parametrize("weights", [{}, {"a": -1}, {"a": 0}])
    def test_rejects_bad_weights(self, weights):
        with pytest.raises(ValueError):
            allocate(10, weights)

    def test_rejects_negative_total(self):
        with pytest.raises(ValueError):
            allocate(-1, {"a": 1})


class TestPack:
    def test_highest_score_goes_first(self):
        res = pack([item("low", score=0.1), item("high", score=0.9)], {"semantic": 10})
        assert [p.item_id for p in res.zones["semantic"]] == ["high"]
        assert res.dropped == ["low"]

    def test_degrades_detail_to_fit(self):
        res = pack([item("m", full=50, summary=20, skeleton=5, reference=1)], {"semantic": 8})
        assert res.levels() == {"m": Level.SKELETON}
        assert res.expandable == ["m"]

    def test_uses_most_detail_that_fits(self):
        res = pack([item("m", full=50, summary=20, skeleton=5)], {"semantic": 25})
        assert res.levels() == {"m": Level.SUMMARY}
        assert res.expandable == []

    def test_respects_min_level(self):
        res = pack([item("m", full=5, summary=3, min_level=Level.SUMMARY)], {"semantic": 100})
        assert res.levels() == {"m": Level.SUMMARY}

    def test_never_exceeds_zone_budget_without_spill(self):
        items = [item(f"i{n}", full=7, summary=3, score=n) for n in range(10)]
        res = pack(items, {"semantic": 20}, spill=False)
        assert res.used["semantic"] <= 20
        assert len(res.dropped) + len(res.zones["semantic"]) == 10

    def test_spill_uses_other_zones_slack(self):
        items = [item("a", zone="semantic", full=15), item("b", zone="episodic", full=1)]
        budgets = {"semantic": 10, "episodic": 10}
        assert pack(items, budgets, spill=False).dropped == ["a"]
        res = pack(items, budgets, spill=True)
        assert res.dropped == []
        assert res.total_used <= sum(budgets.values())

    def test_unknown_zone_is_dropped(self):
        res = pack([item("x", zone="nowhere")], {"semantic": 100})
        assert res.dropped == ["x"]

    def test_custom_tokenizer(self):
        res = pack([item("m", full=3)], {"semantic": 1}, tokenizer=lambda s: 1)
        assert res.used["semantic"] == 1

    def test_render(self):
        res = pack(
            [item("a", zone="semantic", full=1), item("b", zone="episodic", full=1)],
            {"episodic": 10, "semantic": 10, "workspace": 10},
        )
        out = res.render()
        assert out.index("<episodic>") < out.index("<semantic>")
        assert "<workspace>" not in out


def test_renderings_from_text():
    r = renderings_from_text("First sentence. Second sentence.", reference="[note-1]")
    assert r[Level.SKELETON] == "First sentence"
    assert Level.SUMMARY not in r
    assert r[Level.REFERENCE] == "[note-1]"
    long = renderings_from_text("x" * 500, summary="short summary", skeleton_chars=20)
    assert long[Level.SUMMARY] == "short summary"
    assert len(renderings_from_text("y" * 500, skeleton_chars=20)[Level.SKELETON]) == 20
