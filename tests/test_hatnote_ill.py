import asyncio

from wiki_translation_harness.hatnote_ill import add_ill_to_hatnotes


def _run(text, source, present):
    async def exists(titles):
        return {t: t in present for t in titles}

    return asyncio.run(add_ill_to_hatnotes(text, source, exists))


def test_missing_further_targets_become_ill_in_a_hatnote():
    # Regression (Karl Marx): both targets redlinked with no interwiki.
    text = "==== A ====\n{{Shih|Kritika e ekonomisë politike|Ekonomia marksiste}}\nBody"
    source = "==== A ====\n{{further|Critique of political economy|Marxian economics}}\n"
    patched, converted = _run(text, source, set())
    assert patched == (
        "==== A ====\n{{Hatnote|Lexo më tepër: {{ill|Kritika e ekonomisë politike|en|Critique of political economy}}"
        " dhe {{ill|Ekonomia marksiste|en|Marxian economics}}}}\nBody"
    )
    assert converted == ["Kritika e ekonomisë politike", "Ekonomia marksiste"]


def test_existing_target_is_left_alone():
    text = "{{Kryesor|Londra}}"
    assert _run(text, "{{Main|London}}", {"Londra"}) == (text, [])


def test_mixed_call_links_the_existing_target_plainly():
    patched, _ = _run("{{Shih|A|B}}", "{{Further|X|Y}}", {"A"})
    assert patched == "{{Hatnote|Lexo më tepër: [[A]] dhe {{ill|B|en|Y}}}}"


def test_unpairable_call_is_left_alone():
    text = "{{Kryesor|A}}"
    assert _run(text, "{{Main|X|Y}}", set()) == (text, [])


def test_pairing_skips_source_hatnotes_the_model_already_rewrote():
    # Karl Marx: the model had turned the one-target {{Further}} into {{Hatnote}}.
    source = "{{Further|Human nature}}\n{{Further|Critique|Marxian economics}}"
    text = "{{Hatnote|Lexo më tepër: {{ill|Natyra|en|Human nature}}}}\n{{Shih|Kritika|Ekonomia}}"
    patched, converted = _run(text, source, set())
    assert patched.endswith("{{Hatnote|Lexo më tepër: {{ill|Kritika|en|Critique}} dhe {{ill|Ekonomia|en|Marxian economics}}}}")
    assert converted == ["Kritika", "Ekonomia"]


def test_target_already_written_as_ill_is_not_double_wrapped():
    # Regression (Poverty): {{Shih|{{ill|..}}}} rendered "[[Slums [en]]] [en]".
    text = "{{Shiko gjithashtu|{{ill|Lagjet e varfra|en|Slums}}|Fëmijët}}"
    patched, converted = _run(text, "{{See also|Slums|Street children}}", set())
    assert patched == (
        "{{Hatnote|Shih edhe: {{ill|Lagjet e varfra|en|Slums}} dhe {{ill|Fëmijët|en|Street children}}}}"
    )
    assert converted == ["Fëmijët"]


def test_plain_text_hatnote_written_by_the_model_gets_an_ill():
    # Regression (ALS): {{Hatnote|Shih edhe: plain}} stayed unlinked.
    text = "{{Hatnote|Shih edhe: Sëmundjet e neuroneve motorikë}}"
    patched, converted = _run(text, "{{See also|Motor neuron diseases}}", set())
    assert patched == "{{Hatnote|Shih edhe: {{ill|Sëmundjet e neuroneve motorikë|en|Motor neuron diseases}}}}"
    assert converted == ["Sëmundjet e neuroneve motorikë"]


def test_plain_text_hatnote_with_existing_target_is_left_alone():
    text = "{{Hatnote|Shih edhe: Londra}}"
    assert _run(text, "{{See also|London}}", {"Londra"}) == (text, [])


def test_a_hatnote_the_model_dropped_does_not_shift_later_sections():
    # Regression (Aircraft, Mathematical analysis): pairing by order across the
    # article gave each later hatnote the previous section's English title.
    source = "Lead\n== A ==\n{{Main|Rotorcraft}}\nx 1901\n== B ==\n{{Main|Fixed-wing aircraft}}\ny 1902"
    text = "Hyrje\n== A ==\nx 1901\n== B ==\n{{Kryesor|Avion me krahë fiks}}\ny 1902"
    patched, _ = _run(text, source, set())
    assert "{{ill|Avion me krahë fiks|en|Fixed-wing aircraft}}" in patched
    assert "Rotorcraft" not in patched


def test_hatnote_in_a_section_without_a_source_hatnote_is_left_alone():
    source = "== A ==\n{{Main|X}}\n== B ==\nbody"
    text = "== A ==\nbody\n== B ==\n{{Kryesor|Y}}"
    assert _run(text, source, set()) == (text, [])
