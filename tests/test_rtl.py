"""Verilog handling without a model: module-aware chunking, code similarity, near-duplicate groups.

What must hold: chunks cover the whole design text in order and never cut a module that fits;
an oversized module becomes windows within the token budget; similarity is 1 for the same code
(whatever its comments and whitespace) and duplicates are grouped transitively.
"""
from __future__ import annotations

import json

from transformers import AutoTokenizer

from embedding.rtl.chunking import chunk_design, load_design, module_spans
from embedding.rtl.similarity import dedup_groups, design_tokens, jaccard, shingles, structure_score

from conftest import DIFFUSION, FIX

TOK = AutoTokenizer.from_pretrained(DIFFUSION)


def test_chunks_cover_the_design_in_order():
    d = load_design(FIX / "designs/shift_mac", ["latch_map.v"])
    chunks = chunk_design(d.text, TOK, 4000, 16)
    assert len(chunks) == 1 and chunks[0].line_start == 0 and chunks[0].line_end == len(d.text.split("\n"))
    small = chunk_design(d.text, TOK, 120, 16)
    assert len(small) >= 2
    assert all(len(c.ids) <= 120 for c in small)
    assert all(a.line_start <= b.line_start for a, b in zip(small, small[1:]))
    covered = set()
    for c in small:
        covered |= set(range(c.line_start, c.line_end))
    assert covered >= {i for i, l in enumerate(d.text.splitlines()) if l.strip()}


def test_modules_are_not_cut_when_they_fit():
    d = load_design(FIX / "designs/shift_mac", ["latch_map.v"])
    spans = module_spans(d.text)
    assert [s[0] for s in spans] == ["mac", "shifter"]
    for c in chunk_design(d.text, TOK, 200, 16):
        for _, a, b in spans:
            inside = c.line_start <= a and b <= c.line_end
            apart = c.line_end <= a or b <= c.line_start
            assert inside or apart or c.meta.get("split")


def test_oversized_module_becomes_windows():
    d = load_design(FIX / "designs/uart_tx", ["latch_map.v"])
    chunks = chunk_design(d.text, TOK, 80, 8)
    assert len(chunks) > 3 and all(len(c.ids) <= 80 for c in chunks)
    assert any(c.meta.get("split") for c in chunks)


def test_similarity_ignores_comments_and_whitespace():
    a = (FIX / "designs/counter/rtl/counter.v").read_text()
    b = "/* other header */\n" + a.replace("    ", "\t").replace("// wraps around", "")
    assert jaccard(shingles(design_tokens(a)), shingles(design_tokens(b))) == 1.0
    c = (FIX / "designs/fifo/rtl/fifo.v").read_text()
    assert jaccard(shingles(design_tokens(a)), shingles(design_tokens(c))) < 0.2


def test_dedup_groups_and_keeps_the_best_written_copy():
    a = (FIX / "designs/counter/rtl/counter.v").read_text()
    squeezed = " ".join(a.replace("// wraps around", "").replace("// Up counter with synchronous reset and enable", "").split())
    texts = {"1_counter": squeezed, "2_counter": a, "3_fifo": (FIX / "designs/fifo/rtl/fifo.v").read_text()}
    group, kept = dedup_groups(texts, 0.8)
    assert group["1_counter"] == group["2_counter"] != group["3_fifo"]
    assert "2_counter" in kept and "1_counter" not in kept                 # the commented, indented copy
    assert structure_score(a) > structure_score(squeezed)
    _, kept_id = dedup_groups(texts, 0.8, order=lambda i: int(i.split("_")[0]))
    assert "1_counter" in kept_id


def test_fixture_data_is_well_formed():
    rows = [json.loads(l) for l in (FIX / "data.jsonl").read_text().splitlines()]
    assert all({"instruction", "input", "output"} <= set(r) for r in rows)
