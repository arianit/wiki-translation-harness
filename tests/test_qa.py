from wiki_translation_harness.qa import run_qa_checks

CLEAN = (
    "Text.<ref>{{cite web|url=https://x.org|title=T|language=en}}</ref>\n\n"
    "== Referimet ==\n{{Reflist}}\n"
)


def _kinds(text: str) -> set[str]:
    return {i.kind for i in run_qa_checks(text)}


def test_clean_article_has_no_findings():
    assert run_qa_checks(CLEAN) == []


def test_flags_grc_even_inside_a_language_list():
    assert "qa_language_grc" in _kinds(CLEAN + "{{cite web|url=u|language=en, grc}}")


def test_flags_bare_month_and_albanian_month_dates():
    assert "qa_bare_month_date" in _kinds(CLEAN + "{{cite web|url=u|date=2016-03}}")
    assert "qa_albanian_month_date" in _kinds(CLEAN + "{{cite web|url=u|date=Mars 2008}}")
    assert "qa_bare_month_date" not in _kinds(CLEAN + "{{cite web|url=u|date=2016-03-14}}")


def test_cite_web_without_url_but_chapter_url_alone_is_fine():
    assert "qa_cite_web_no_url" in _kinds(CLEAN + "{{cite web|title=T}}")
    assert "qa_cite_web_no_url" not in _kinds(CLEAN + "{{cite web|chapter-url=https://x|title=T}}")


def test_orphan_url_qualifier_is_not_satisfied_by_archive_url():
    text = CLEAN + "{{cite book|title=T|archive-url=https://web.archive.org/web/2020/https://x|archive-date=2020-01-01}}"
    assert "qa_cite_orphan_url_qualifier" in _kinds(text)
    assert "qa_cite_orphan_url_qualifier" not in _kinds(CLEAN + "{{cite book|url=https://x|access-date=2020-01-01}}")


def test_broken_templates_and_image_option():
    for snippet, kind in [
        ("{{transliteration|hbo|Mōše}}", "qa_broken_transliteration"),
        ("{{tlit|hbo|Mōše}}", "qa_broken_transliteration"),
        ("{{Native name|ar|x}}", "qa_broken_native_name"),
        ("{{cite tweet|user=a|number=1}}", "qa_cite_tweet"),
        ("[[Skeda:X.jpg|miniaturë|caption]]", "qa_miniature_option"),
        ("[[File:X.jpg|miniatura|caption]]", "qa_miniature_option"),
        ("[[File:X.jpg|mini|caption]]", "qa_miniature_option"),
        ("[[File:X.jpg|sinistra|miniatura|caption]]", "qa_miniature_option"),
        ("{{Shih edhe|Foo}}", "qa_shih_edhe_template"),
        ("{{Kryesor|[[Foo]]}}", "qa_hatnote_wrapped_param"),
    ]:
        assert kind in _kinds(CLEAN + snippet), snippet


def test_native_name_list_is_not_flagged():
    assert "qa_broken_native_name" not in _kinds(CLEAN + "{{native name list|tag1=ar|name1=x}}")


def test_sfnmp_duplicate_year_param():
    assert "qa_sfnmp_duplicate_param" in _kinds(CLEAN + "{{Sfnmp|Foo|2020|p=1|2=Smith|2y=Jones|2y=2019|2p=5}}")
    assert "qa_sfnmp_duplicate_param" not in _kinds(
        CLEAN + "{{Sfnmp|Foo|2020|p=1|2=Smith|2last2=Jones|2y=2019|2p=5}}"
    )


def test_missing_reflist_is_anchored_to_the_last_line():
    text = "Text.<ref>{{cite web|url=u|language=en}}</ref>\n\n== Burimet ==\nx"
    (issue,) = [i for i in run_qa_checks(text) if i.kind == "qa_missing_reflist"]
    assert issue.line_number == text.count("\n") + 1
    assert "qa_missing_reflist" not in _kinds("No citations at all.")


def test_empty_url_counts_as_missing():
    with_url = CLEAN.replace("{{Reflist}}", "{{Reflist}}") + "<ref>{{cite web|url=https://y.org|title=Y|language=en}}</ref>"
    empty = CLEAN + "<ref>{{cite web|url= |title=Y|language=en}}</ref>"
    assert "qa_cite_web_no_url" not in _kinds(with_url)
    assert "qa_cite_web_no_url" in _kinds(empty)


def test_entry_url_satisfies_orphan_url_qualifier():
    text = CLEAN + "{{Cite encyclopedia|entry=X|entry-url=https://x|access-date=2021-02-06}}"
    assert "qa_cite_orphan_url_qualifier" not in _kinds(text)


def test_bare_items_in_a_topic_list_are_flagged():
    text = CLEAN + "== Shiko edhe ==\n* Politika e vaksinimit\n* [[Vaksina|vaksinat]]\n"
    issues = [i for i in run_qa_checks(text) if i.kind == "qa_unlinked_list_item"]
    assert [i.snippet for i in issues] == ["* Politika e vaksinimit"]


def test_numbered_bare_disease_items_are_flagged():
    text = CLEAN + "== Lista ==\n# Ethet e verdha\n# [[Malaria]]\n"
    assert "qa_unlinked_list_item" in _kinds(text)


def test_reference_and_prose_bullets_are_not_flagged():
    text = CLEAN + (
        "== Lidhje të jashtme ==\n* Përmbledhje\n"
        "== Lista ==\n* Ky është një fjali e plotë.\n* {{ill|Hipoteza|en|Hypothesis}}\n"
    )
    assert "qa_unlinked_list_item" not in _kinds(text)


def test_raw_en_link_in_a_list_is_flagged():
    text = CLEAN + "== Shiko edhe ==\n* [[:en:Diffusing capacity|Kapaciteti i difuzionit]]\n"
    assert "qa_raw_en_link_in_list" in _kinds(text)
    assert "qa_raw_en_link_in_list" not in _kinds(CLEAN + "Shih [[:en:Foo|foo]] në tekst.\n")


def test_section_with_only_a_hatnote_is_flagged_as_empty():
    text = CLEAN + "\n== Raporti gjinor ==\n{{Hatnote|Artikulli kryesor: {{ill|Raporti gjinor|en|Sex ratio}}}}\n\n== Tjetër ==\nTekst.\n"
    assert "qa_empty_section" in _kinds(text)


def test_section_with_text_or_subsections_is_not_empty():
    with_text = "== A ==\n{{Hatnote|Artikulli kryesor: X}}\nTekst.\n\n== B ==\nTekst.\n"
    parent = "== A ==\n{{Hatnote|Artikulli kryesor: X}}\n=== A1 ===\nTekst.\n"
    assert "qa_empty_section" not in _kinds(with_text)
    assert "qa_empty_section" not in _kinds(parent)


def test_bold_definition_bullets_are_not_unlinked_topic_items():
    text = CLEAN + "\n== Llojet ==\n* '''raporti parësor''' — në fekondim\n* '''raporti dytësor''' — në lindje\n"
    assert "qa_unlinked_list_item" not in _kinds(text)


def test_flags_plain_text_hatnote_targets_in_dalloje_and_free_text_hatnote():
    # Desert regression: Dalloje with a bare word, free-text Hatnote with bare titles.
    assert "qa_hatnote_bare_target" in _kinds(CLEAN + "{{Dalloje|Ëmbëlsira}}")
    assert "qa_hatnote_bare_target" in _kinds(
        CLEAN + "{{Hatnote|terrenin e thatë; klimën shkretinore; Shkretëtira (kthjellim)}}"
    )


def test_hatnote_with_ill_or_link_targets_is_fine():
    assert "qa_hatnote_bare_target" not in _kinds(
        CLEAN + "{{Dalloje|text=Mos të ngatërrohet me {{ill|Ëmbëlsira|en|Dessert}}.}}"
    )
    assert "qa_hatnote_bare_target" not in _kinds(
        CLEAN + "{{Hatnote|Artikulli kryesor: [[Shkretëtira]]}}"
    )


def test_plain_entries_in_ordinary_article_sections_are_allowed():
    text = CLEAN + "== Arsimi ==\n* Politeknikumi Grace\n* [[Universiteti i Lagosit]]\n"
    assert "qa_unlinked_list_item" not in _kinds(text)


def test_flags_code_fence_date_and_age_order_and_ill_in_link():
    kinds = _kinds(CLEAN + "```\n{{death date and age|1945|4|12|1882|1|30}} [[{{ill|Jaku|en|Yak}}]]\n")
    assert {"qa_code_fence", "qa_date_and_age_order", "qa_ill_inside_wikilink"} <= kinds


def test_empty_section_faithful_to_source_not_flagged():
    source = "== Further reading ==\n{{Main|Bibliography of France}}\n\n== References ==\n{{reflist}}\n"
    text = CLEAN + "\n== Literatura e mëtejshme ==\n{{Hatnote|Artikulli kryesor: {{ill|Bibliografia|en|Bibliography of France}}}}\n"
    assert "qa_empty_section" in _kinds(text)
    assert "qa_empty_section" not in {i.kind for i in run_qa_checks(text, source)}
    stub = text + "\n== Tjetër ==\n{{Kryesor|X}}\n"
    assert "qa_empty_section" in {i.kind for i in run_qa_checks(stub, source)}
