"""Printed-text parsing and evidence rules. Inputs are real OCR outputs observed on card scans,
including the ones that exposed bugs (marked REGRESSION)."""
from jestersvault.vision.ocr import parse_footer, parse_title, parse_lines
from jestersvault.vision.evidence import evaluate, title_ratio
from jestersvault.vision.ocr import OcrReading

KNOWN = {"m21", "2xm", "lea", "sld", "cmr", "plst", "7ed"}


def foot(*lines, conf=0.95):
    return parse_footer(list(lines), [conf] * len(lines), KNOWN)


def test_modern_footer():
    assert foot("001/274 M", "M21· EN RAYMOND SWANLAND", "TM & © 2020 Wizards of the Coast") == (1, 274, "m21")


def test_title_text_is_never_a_set_code():
    """REGRESSION: title 'Pack Leader' parsed as set 'LEA' + language 'DE' (from 'LEADER')."""
    assert foot("Pack Leader", "2/2", "029/274 R", "M21· EN RUDY SISWANTO")[2] == "m21"
    assert foot("Pack Leader")[2] is None


def test_colon_separated_and_old_frame_totals():
    assert foot("Illus. Gary Ruddell", "©2001 Wizards of the Coast, Inc. 85:350")[:2] == (85, 350)


def test_bare_number_with_rarity_letter():
    assert foot("336", "M", "M21 ★ EN ERIC DESCHAMPS") == (336, None, "m21")


def test_star_before_language_code():
    assert foot("084", "R", "SLD★EN", "BRIGITTE ROKA")[2] == "sld"


def test_power_toughness_is_not_a_collector_number():
    assert foot("2/2", "TM & © 2020 Wizards of the Coast")[:2] == (None, None)


def test_unknown_set_codes_are_dropped():
    assert foot("123/200 R", "ZZQ· EN SOMEONE")[2] is None      # not a real set: OCR noise, ignore


def test_low_confidence_text_is_ignored():
    assert parse_footer(["001/274 M"], [0.3], KNOWN) == (None, None, None)


def test_title_words_split_across_boxes_are_joined_in_order():
    words = [("Breach", 0.9, 120.0), ("Mana", 0.9, 30.0), ("8", 0.9, 300.0)]   # '8' = mana-cost glyph noise
    assert parse_title(words) == "Mana Breach"


def cand(name="Counterspell", set_code="m21", number="29", **data):
    return {"name": name, "set_code": set_code, "collector_number": number, "data": data}


def test_exact_printing_evidence():
    ev = evaluate(OcrReading(title="Pack Leader", number=29, total=274, set_code="m21"),
                  cand("Pack Leader", "m21", "29", printed_size=274))
    assert ev["level"] == "strong" and not ev["contradicts"]


def test_unreadable_is_not_a_contradiction():
    """Alpha cards print no number or set code: 'not read' must stay neutral."""
    ev = evaluate(OcrReading(title="Animate Wall"), cand("Animate Wall", "lea", "1"))
    assert ev["level"] == "card" and not ev["contradicts"]
    ev = evaluate(OcrReading(), cand())
    assert ev["level"] == "none" and not ev["contradicts"]


def test_the_list_reprint_prints_original_set_code():
    """REGRESSION: card printed 'CMR' but Scryfall files it under 'plst'; title matches, so no contradiction."""
    ev = evaluate(OcrReading(title="Counterspell", set_code="cmr"), cand("Counterspell", "plst", "CMR-395"))
    assert not ev["contradicts"]


def test_wrong_number_with_wrong_title_contradicts():
    ev = evaluate(OcrReading(title="Shock", number=219, set_code="7ed"), cand("Giant Growth", "7ed", "250"))
    assert ev["contradicts"] and ev["level"] != "strong"


def test_collector_number_formats():
    for cn in ("219", "219★", "CMR-395"):
        n = 395 if cn.startswith("CMR") else 219
        assert evaluate(OcrReading(number=n), cand(number=cn))["number"] is True


def test_double_faced_names_match_either_face():
    assert title_ratio("Delver of Secrets", "Delver of Secrets // Insectile Aberration") > 0.95


def test_set_code_and_language_in_separate_boxes():
    """REGRESSION: 'TST' and 'EN' came back as two OCR boxes, so no set code was found."""
    assert foot("014/150 C", "LEA", "EN")[2] == "lea"
    assert foot("Plains", "EN")[2] is None            # a bare language code with no set before it
