import asyncio

from wiki_translation_harness.layout_fixes import (
    blank_line_before_headings,
    fix_archive_dates,
    fix_as_of,
    fix_common_qa_markup,
    fix_date_and_age_order,
    link_existing_dalloje_targets,
    prune_missing_pushpin_maps,
    replace_templates_with_missing_helpers,
    restore_numeric_infobox_params,
    replace_missing_excerpts,
    fix_dalloje_preposition,
    fix_ill_category_titles,
    unnest_ill_in_wikilinks,
)


def test_unnest_ill_with_label():
    t = "x [[{{ill|Pëlqimi|en|Consent of the governed}}|pëlqimi i të qeverisurve]] y"
    out, n = unnest_ill_in_wikilinks(t)
    assert out == "x {{ill|Pëlqimi|en|Consent of the governed|lt=pëlqimi i të qeverisurve}} y"
    assert n == 1


def test_unnest_ill_without_label():
    out, _ = unnest_ill_in_wikilinks("[[{{ill|Protektorati|en|the Protectorate}}]]")
    assert out == "{{ill|Protektorati|en|the Protectorate}}"


def test_heading_gets_blank_line():
    out, n = blank_line_before_headings("para\n====Deliberimi====\ntext\n==A==\n===B===\n\n==C==")
    assert out == "para\n\n====Deliberimi====\ntext\n\n==A==\n===B===\n\n==C=="
    assert n == 2


def test_archive_date_follows_wayback_timestamp():
    t = "{{cite web|archive-url=https://web.archive.org/web/20190905232450/https://x.org|archive-date=2015-12-08}}"
    out, n = fix_archive_dates(t)
    assert "archive-date=2019-09-05" in out and n == 1


def test_archive_date_english_format():
    out, _ = fix_archive_dates("{{cite web|archive-date=22 February 2024|url=u}}")
    assert "archive-date=2024-02-22" in out


def test_missing_excerpt_becomes_ill_hatnote():
    async def exists(titles):
        return {t: False for t in titles}

    out, rep = asyncio.run(
        replace_missing_excerpts(
            "{{Excerpt|Demokracia procedurale|paragraphs=1}}", exists, "{{Excerpt|Procedural democracy|paragraphs=1}}"
        )
    )
    assert out == "{{Hatnote|Artikulli kryesor: {{ill|Demokracia procedurale|en|Procedural democracy}}}}"
    assert rep == ["Procedural democracy"]


def test_english_dates_become_iso():
    t = "{{cite web|date=February 2019|access-date=27 November 2025|archive-date=Jan 5, 2020|url=u}}"
    out, n = fix_archive_dates(t)
    assert "date=February 2019|" in out and "access-date=2025-11-27|" in out and "archive-date=2020-01-05|" in out
    assert n == 2


def test_ill_inside_link_label():
    out, _ = unnest_ill_in_wikilinks("[[Steven Levitsky|{{ill|Steven Levitsky|en|Steven Levitsky}}]] thotë")
    assert out == "{{ill|Steven Levitsky|en|Steven Levitsky}} thotë"


def test_albanian_month_only_date_restored_to_english():
    out, n = fix_archive_dates("{{cite web|url=u|date=Dhjetor 2021|access-date=Nëntor 2022}}")
    assert "date=December 2021|" in out and "access-date=November 2022}}" in out and n == 2


def test_bare_year_month_date_restored_to_english():
    out, n = fix_archive_dates("{{cite web|url=u|date=2008-03|access-date=2024-10}}")
    assert "date=March 2008" in out and "access-date=October 2024" in out
    assert n == 2
    out, _ = fix_archive_dates("{{cite web|url=u|date=2024-10-05}}")
    assert "date=2024-10-05" in out


def test_as_of_with_month_becomes_year_plus_alt():
    from wiki_translation_harness.layout_fixes import fix_as_of

    src = "Fjali.<ref>x</ref> {{As of|April 2021}} a. Dhe, {{As of|2021|April|lang=sq}} b ({{as of|2023|11|30}}) {{As of|2025|lc=y}}"
    out, n = fix_as_of(src)
    assert out == (
        "Fjali.<ref>x</ref> {{As of|2021|alt=Që nga prilli 2021}} a. Dhe, {{As of|2021|alt=që nga prilli 2021}} b "
        "({{As of|2023|alt=që nga 30 nëntori 2023}}) {{As of|2025|lc=y}}"
    )
    assert n == 3


def test_age_template_expanded_to_plain_text():
    from wiki_translation_harness.layout_fixes import expand_age_templates

    out, n = expand_age_templates(
        "|{{Age in years and days nts|1946|02|02|1952|11|10}}|x|{{Age in years and days nts|1945|10|24|1946|02|02}}|{{Age in years and days nts|2017|01|01}}|"
    )
    assert out == "|6 vjet, 282 ditë|x|101 ditë||" and n == 3


def test_broken_wayback_urls_are_rebuilt():
    from wiki_translation_harness.layout_fixes import fix_wayback_urls

    src = (
        "a=https://web.archive.org/web/2020/01/2020-01-29133126/https://web.archive.org/web/2020/01/2020-01-29133126/https://x.com/p "
        "b=https://web.archive.org/web/2020-05-16/052110/https://x.com/q c=https://web.archive.org/web/2020/05/11/150234/https://x.com/r "
        "d=https://web.archive.org/web/20200606054536/https://x.com/s"
    )
    out, n = fix_wayback_urls(src)
    assert out == (
        "a=https://web.archive.org/web/20200129133126/https://x.com/p "
        "b=https://web.archive.org/web/20200516052110/https://x.com/q c=https://web.archive.org/web/20200511150234/https://x.com/r "
        "d=https://web.archive.org/web/20200606054536/https://x.com/s"
    )
    assert n == 3


def test_agency_folded_into_publisher():
    from wiki_translation_harness.layout_fixes import fix_cs1_agency

    out, n = fix_cs1_agency("{{cite news|title=T|agency=AFP|date=2009}}{{cite web|publisher=chinaview.cn|agency=Xinhua}}")
    assert out == "{{cite news|title=T|publisher=AFP|date=2009}}{{cite web|publisher=Xinhua; chinaview.cn}}" and n == 2


def test_redirect_hatnotes_removed():
    from wiki_translation_harness.layout_fixes import remove_redirect_hatnotes

    src = (
        "{{Short description|x}}\n{{Redirect|UN|përdorime të tjera|UN (kthjellim)|dhe|KB (kthjellim)}}\n"
        "{{redirect2|A|B}}\n{{Redirect-distinguish|X|Y}}\n{{Hatnote|Shih edhe: [[Z]]}}\nTekst {{Redirectx}}"
    )
    out, n = remove_redirect_hatnotes(src)
    assert out == "{{Short description|x}}\n{{Hatnote|Shih edhe: [[Z]]}}\nTekst {{Redirectx}}" and n == 3


def test_project_furniture_removed():
    from wiki_translation_harness.layout_fixes import remove_project_furniture

    src = "{{Other uses}}\n{{Pp-vandalism|small=yes}}\nTekst {{Other uses|foo}}"
    out, n = remove_project_furniture(src)
    assert out == "\n\nTekst " and n == 3


def test_project_furniture_removes_semi_protection_and_english_variant_tags():
    from wiki_translation_harness.layout_fixes import remove_project_furniture

    src = (
        "{{Pp-semi-indef}}\n{{Use British English|date=October 2024}}\n"
        "{{Use dmy dates|date=October 2024}}\n{{Use mdy dates|date=August 2024}}\nTekst"
    )
    out, n = remove_project_furniture(src)
    assert out.strip() == "Tekst" and n == 4


def test_project_furniture_does_not_remove_similar_prose_or_templates():
    from wiki_translation_harness.layout_fixes import remove_project_furniture

    src = "Other uses\n{{Other uses note}}\n{{Pp-vandalism-warning}}"
    out, n = remove_project_furniture(src)
    assert out == src and n == 0


def test_month_only_date_restored_in_maintenance_templates():
    out, n = fix_archive_dates(
        "A.{{Citim i duhur|date=Shtator 2023}} B.{{Lidhje e vdekur|date=2017-08 |bot=IABot}}"
    )
    assert "{{Citim i duhur|date=September 2023}}" in out
    assert "{{Lidhje e vdekur|date=August 2017 |bot=IABot}}" in out
    assert n == 2


def test_full_dates_in_maintenance_templates_left_alone():
    out, n = fix_archive_dates("{{Citim i duhur|date=22 February 2024}}")
    assert out == "{{Citim i duhur|date=22 February 2024}}" and n == 0


def test_common_qa_markup_repairs_wrapped_hatnote_and_shih():
    from wiki_translation_harness.layout_fixes import fix_common_qa_markup

    out, n = fix_common_qa_markup("{{Shih edhe|{{ill|Foo|en|Foo}}}}")
    assert out == "{{Hatnote|Shih edhe: {{ill|Foo|en|Foo}}}}"
    assert n == 2


def test_common_qa_markup_closes_single_missing_wikilink_bracket():
    from wiki_translation_harness.layout_fixes import fix_common_qa_markup

    out, n = fix_common_qa_markup("[[Bagdadi|Bagdad], në Irak.")
    assert out == "[[Bagdadi|Bagdad]], në Irak."
    assert n == 1


def test_common_qa_markup_restores_url_from_archive_url():
    from wiki_translation_harness.layout_fixes import fix_common_qa_markup

    out, n = fix_common_qa_markup(
        "{{cite web|title=T|archive-url=https://web.archive.org/web/20200102030405/https://example.org/a|archive-date=2020-01-02}}"
    )
    assert "|url=https://example.org/a" in out
    assert n == 1


def test_common_qa_markup_drops_unrecoverable_archive_qualifiers():
    from wiki_translation_harness.layout_fixes import fix_common_qa_markup

    out, n = fix_common_qa_markup("{{cite web|title=T|archive-url=broken|archive-date=2020-01-02|access-date=2020-02-03}}")
    assert "archive-url" not in out and "archive-date" not in out and "access-date" not in out
    assert n == 3


def test_project_furniture_removes_portal_templates():
    from wiki_translation_harness.layout_fixes import remove_project_furniture

    src = "Tekst\n{{Portal|Kina|Azia}}\n{{Portal bar|Mjekësia}}\n{{Portale|Puglia}}\n{{Portali|Pakistani}}\nFund"
    out, n = remove_project_furniture(src)
    assert "ortal" not in out and "Tekst" in out and "Fund" in out and n == 4


def test_date_and_age_reordered_to_day_month_year():
    out, n = fix_date_and_age_order(
        "{{death date and age|1945|4|12|1882|1|30|df=yes}} {{Birth date and age|1936|8|17}}"
    )
    assert out == "{{death date and age|12|4|1945|30|1|1882|df=yes}} {{Birth date and age|17|8|1936}}"
    assert n == 2


def test_date_and_age_already_day_first_untouched():
    text = "{{birth date and age|17|8|1936}} {{death date and age|1945|4}}"
    assert fix_date_and_age_order(text) == (text, 0)


def test_as_of_with_albanian_month_gets_alt_label():
    out, n = fix_as_of("Tekst. {{As of|qershor 2023}}, UNESCO {{As of|2023|maji}}")
    assert out == "Tekst. {{As of|2023|alt=Që nga qershori 2023}}, UNESCO {{As of|2023|alt=që nga maji 2023}}"
    assert n == 2


def test_localized_infobox_numbers_restored_from_source():
    source = "{{Infobox country\n| Gini = 27.6\n| HDI = 0.763\n| area_km2 = 1,648,195\n| population = 89\n| motto = X\n}}"
    text = "{{Infobox country\n| Gini = 27,6\n| HDI = 0,763\n| area_km2 = 1.648.195\n| population = 90\n| motto = Y\n}}"
    out, n = restore_numeric_infobox_params(text, source)
    assert out == "{{Infobox country\n| Gini = 27.6\n| HDI = 0.763\n| area_km2 = 1,648,195\n| population = 90\n| motto = Y\n}}"
    assert n == 3


def test_code_fence_lines_removed():
    out, n = fix_common_qa_markup("```wikitext\nTekst.\n```\n")
    assert out == "Tekst.\n"
    assert n == 2


def test_templates_with_missing_helpers_written_out():
    out, n = replace_templates_with_missing_helpers(
        "a {{marriage|[[Filipa]]|1479|1484|end=died}} b {{Fjalë për fjalë|mendime të mira}} "
        "c |id={{ProQuest|307230206}} d {{marriage|X}}"
    )
    assert out == (
        'a [[Filipa]] (m. 1479; vdekur 1484) b fjalë për fjalë "mendime të mira" '
        "c |id=[https://www.proquest.com/docview/307230206 ProQuest 307230206] d {{marriage|X}}"
    )
    assert n == 3


def test_dalloje_with_existing_targets_gets_explicit_links():
    async def existing(titles):
        return {"Uashington": True, "Gjuha": True, "Mungon": False}

    out, n = asyncio.run(link_existing_dalloje_targets(
        "{{Dalloje|Uashington}}\n{{Dalloje|Gjuha|Mungon}}\n{{Dalloje|text={{ill|A|en|B}}}}", existing
    ))
    assert out == "{{Dalloje|text=[[Uashington]]}}\n{{Dalloje|Gjuha|Mungon}}\n{{Dalloje|text={{ill|A|en|B}}}}"
    assert n == 1


def test_unnest_ill_with_anchor_drops_anchor():
    out, n = unnest_ill_in_wikilinks("''[[{{ill|Loudetia|en|Loudetia}}#species|Loudetia demeusei]]''")
    assert out == "''{{ill|Loudetia|en|Loudetia|lt=Loudetia demeusei}}''"
    assert n == 1


def test_infobox_number_with_comment_restored():
    out, n = restore_numeric_infobox_params(
        "{{Infobox country\n| Gini = 38,0\n}}", "{{Infobox country\n| Gini = 38.0 <!--number only-->\n}}"
    )
    assert out == "{{Infobox country\n| Gini = 38.0\n}}"
    assert n == 1


def test_cite_tweet_icon_and_not_a_typo_written_out():
    out, n = replace_templates_with_missing_helpers(
        "{{cite tweet |user=PrimeroTSL |number=1372191631072501761 |title=Dear |date=2021-03-17}} "
        "{{En icon}} {{not a typo|🄯}}"
    )
    cite, rest = out.split("}} ", 1)
    assert cite.startswith("{{cite web|url=https://twitter.com/PrimeroTSL/status/1372191631072501761 |title=Dear")
    assert "|author=@PrimeroTSL" in cite and "|website=X (Twitter)" in cite
    assert "user=" not in cite and "number=" not in cite
    assert rest == "{{Ikonë gjuha|en}} 🄯"
    assert n == 3


def test_missing_pushpin_maps_pruned():
    async def existing(titles):
        return {t: t.endswith(("/Asia", "/Africa")) for t in titles}

    text = "{{Infobox settlement\n| pushpin_map = West Bengal#India#Asia\n| x = 1\n}}\n{{Infobox x\n|pushpin_map=Nigeria}}"
    out, n = asyncio.run(prune_missing_pushpin_maps(text, existing))
    assert out == "{{Infobox settlement\n| pushpin_map = Asia\n| x = 1\n}}\n{{Infobox x\n|pushpin_map=}}"
    assert n == 2


def test_disambiguation_links_removed():
    from wiki_translation_harness.layout_fixes import remove_disambiguation_links

    src = (
        "{{Other uses of|X}}\n{{Ky artikull|detin}}\n"
        "{{Ky artikull|a|lojën|Bridge (lojë)|përdorime të tjera|Bridge (kthjellim)|dhe|Bridges (kthjellim)}}\n"
        "{{Dalloje|Lego (kthjellim){{!}}Legos|Laosi}}\n"
        "{{Hatnote|Ky artikull është për shtetin. Për përdorime të tjera, shihni {{ill|S (kthjellim)|en|S (disambiguation)}}.}}\n"
        "{{Hatnote|Për shtetin, shih [[P]]. Për përdorime të tjera, shih Aztek.}}\n"
        "* {{ill|SX (kthjellim)|en|SX (disambiguation)}}\n"
        "Në [[Schwaben (kthjellim)|Švabi]] dhe {{ill|Aspirimi|en|Aspiration (disambiguation)}}."
    )
    out, n = remove_disambiguation_links(src)
    assert out == (
        "{{Ky artikull|a|lojën|Bridge (lojë)}}\n{{Dalloje|Laosi}}\n"
        "{{Hatnote|Për shtetin, shih [[P]].}}\nNë Švabi dhe Aspirimi."
    )
    assert n == 9


def test_disambiguation_pages_are_left_alone():
    from wiki_translation_harness.layout_fixes import remove_disambiguation_links

    src = "* [[Ora (kthjellim)]]\n{{Kthjellim}}"
    assert remove_disambiguation_links(src) == (src, 0)


def test_remove_disambiguation_links_drops_an_emptied_hatnote_group():
    from wiki_translation_harness.layout_fixes import remove_disambiguation_links

    text = "{{Hatnote group|\n{{Other uses}}\n}}\nTeksti."
    assert remove_disambiguation_links(text)[0].strip() == "Teksti."


def test_fix_ill_category_titles():
    out, n = fix_ill_category_titles("* {{ill|Kategoria:Gjeometrat|en|Category:Geometers}}")
    assert (out, n) == ("* {{ill|:Kategoria:Gjeometrat|en|Category:Geometers|lt=Gjeometrat}}", 1)
    out, n = fix_ill_category_titles("{{ill|Category:A|en|Category:A|lt=B}}")
    assert (out, n) == ("{{ill|:Kategoria:A|en|Category:A|lt=B}}", 1)
    assert fix_ill_category_titles(out) == (out, 0)


def test_fix_dalloje_preposition():
    out, n = fix_dalloje_preposition("{{Dalloje|text=nga [[Gjykata]], e cila}}")
    assert (out, n) == ("{{Dalloje|text=[[Gjykata]], e cila}}", 1)
    assert fix_dalloje_preposition("{{Dalloje|text=[[Ngaqë]]}}") == ("{{Dalloje|text=[[Ngaqë]]}}", 0)
