from tenanttune.data.prepare_bank import convert_bank
from tenanttune.data.prepare_legal import convert_ledgar


def test_convert_bank():
    out = convert_bank([{"text": " my card hasn't arrived ", "category": "card_arrival"}])
    assert out == [{"input": "my card hasn't arrived", "output": "card_arrival"}]


def test_convert_ledgar_top_k_and_truncate():
    names = ["Governing Laws", "Notices", "Waivers"]
    rows = [{"text": "x" * 2000, "label": 0}] * 3 + [{"text": "y", "label": 1}] * 2 + [{"text": "z", "label": 2}]
    out, kept = convert_ledgar(rows, names, top_k=2, max_chars=1500)
    assert kept == ["Governing Laws", "Notices"]
    assert len(out) == 5 and max(len(r["input"]) for r in out) == 1500


def test_convert_ledgar_kept_labels_come_from_rows():
    names = ["Governing Laws", "Notices", "Waivers", "Amendments"]
    rows = [{"text": "x", "label": 2}, {"text": "y", "label": 0}]
    out, kept = convert_ledgar(rows, names, top_k=10)
    assert kept == ["Governing Laws", "Waivers"]
    assert {r["output"] for r in out} == set(kept)
