"""Mandatory pre-delivery QA gate: the deterministic half of the wikiqa skill.

wikiqa's checklist is mostly grep-able defect patterns -- known sqwiki bugs
that render as live errors but pass every structural check in validator.py.
Interactive use runs those greps by hand before delivery; this module runs
the same checks on every assembled article, unconditionally, so a defect
can't reach a saved file just because nobody (or no prompt) remembered to
look. Findings are ordinary ValidationIssues (kind prefixed ``qa_``), so
run_assembly_repair localizes and repairs them like any other finding.

Checks already covered elsewhere (``{{Harvc}}``, ``<ref>{{sfn}}</ref>``
double-wrap, orphaned named refs, missing ``|language=``) are not repeated
here -- validator.py / post_process_assembled own those.
"""

from __future__ import annotations

import re

from wiki_translation_harness.models import ValidationIssue
from wiki_translation_harness.validator import _line_number, _snippet

_ALBANIAN_MONTHS = "janar|shkurt|mars|prill|maj|qershor|korrik|gusht|shtator|tetor|nëntor|dhjetor"

_CITE_RE = re.compile(r"\{\{\s*[Cc]ite [a-z]+\s*\|[^{}]*\}\}|\{\{\s*[Cc]itation\s*\|[^{}]*\}\}")
_CITE_WEB_RE = re.compile(r"\{\{\s*[Cc]ite web\s*\|[^{}]*\}\}")
_CITE_JOURNAL_RE = re.compile(r"\{\{\s*cite journal\s*\|[^{}]*\}\}", re.IGNORECASE)
# entry-url / contribution-url / section-url are CS1 aliases of chapter-url
# ({{Cite encyclopedia}} uses entry-url).
# A value must follow: `|url= |title=` and `|url=}}` are as url-less as no |url=.
_URL_RE = re.compile(r"(?<![-a-zA-Z])url\s*=\s*[^\s|}]|(?:chapter|entry|contribution|section)-url\s*=\s*[^\s|}]")
_URL_QUALIFIER_RE = re.compile(r"\b(access-date|archive-url|archive-date)\s*=")
_SFNMP_RE = re.compile(r"\{\{\s*[Ss]fnmp\s*\|[^{}]*\}\}")
_HAS_REFS_RE = re.compile(r"<ref\b|\{\{\s*(?:sfn[a-z]*|harvnb)\s*\|", re.IGNORECASE)
_HAS_REFLIST_RE = re.compile(r"\{\{\s*reflist\b|<references\b", re.IGNORECASE)

# (kind, pattern, message). Each match is one issue.
_PATTERN_CHECKS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "qa_language_grc",
        re.compile(r"language\s*=[a-zA-Z, -]*grc[a-zA-Z, -]*"),
        "|language= containing grc crashes sqwiki's CS1 module; remove the grc token (keep any other language)",
    ),
    (
        "qa_bare_month_date",
        re.compile(r"\b(?:date|archive-date|access-date)\s*=\s*\d{4}-\d{2}(?![-\d])"),
        "bare YYYY-MM date crashes CS1 date parsing; use the original English 'Month YYYY' form for month-only dates",
    ),
    (
        "qa_albanian_month_date",
        re.compile(
            rf"\|\s*(?:date|archive-date|access-date)\s*=\s*(?:{_ALBANIAN_MONTHS})\s+\d{{4}}\b", re.IGNORECASE
        ),
        "Albanian month name in a month-only date crashes CS1; keep the English 'Month YYYY' form",
    ),
    (
        "qa_shih_edhe_template",
        re.compile(r"\{\{\s*Shih edhe\s*\|"),
        "{{Shih edhe}} does not exist on sqwiki; use {{Shiko gjithashtu}}",
    ),
    (
        "qa_hatnote_wrapped_param",
        re.compile(r"\{\{\s*(?:Main|Kryesor|See also|Shiko gjithashtu)\s*\|[^{}\n]*(?:\[\[|\{\{\s*ill)", re.IGNORECASE),
        "hatnote parameter must be a bare title, not [[bracketed]] or a nested {{ill}}; "
        "use {{Hatnote|Artikulli kryesor: {{ill|...}}}} for a target that needs {{ill}}",
    ),
    (
        "qa_raw_en_link_in_list",
        re.compile(r"^[*#]+\s+\[\[:en:[^\]]*\]\]", re.MULTILINE),
        "raw [[:en:...]] link in a list of topics; use {{ill|Display|en|English Title}} so the reader sees "
        "the topic is only on English Wikipedia",
    ),
    (
        "qa_broken_transliteration",
        re.compile(r"\{\{\s*(?:transliteration|tlit)\s*\|", re.IGNORECASE),
        "{{transliteration}}/{{tlit}} are broken on sqwiki; use {{lang|code-Latn|text}}",
    ),
    (
        "qa_broken_native_name",
        re.compile(r"\{\{\s*native name\s*\|", re.IGNORECASE),
        "{{native name}} (singular) throws on every use; use {{lang|code|text}} "
        "({{native name list}} is fine)",
    ),
    (
        "qa_cite_tweet",
        re.compile(r"\{\{\s*cite tweet\b", re.IGNORECASE),
        "{{cite tweet}} is broken on sqwiki; convert to {{cite web}} with the reconstructed tweet URL",
    ),
    (
        "qa_code_fence",
        re.compile(r"^```[\w-]*[ \t]*$", re.MULTILINE),
        "Markdown code fence leaked into the wikitext; delete the ``` line",
    ),
    (
        "qa_date_and_age_order",
        re.compile(r"\{\{\s*(?:birth|death) date and age\s*\|\s*\d{3,4}\s*\|", re.IGNORECASE),
        "sqwiki's {{birth date and age}}/{{death date and age}} take day|month|year; the enwiki "
        "year|month|day order renders 'Gabim: Nevojitet datë e vlefshme'",
    ),
    (
        "qa_ill_inside_wikilink",
        re.compile(r"\[\[\s*\{\{\s*ill\s*\|", re.IGNORECASE),
        "{{ill}} wrapped in a [[wikilink]]; drop the brackets and give the label as |lt= of the {{ill}}",
    ),
    (
        "qa_sfn_unsupported_language",
        re.compile(r"\{\{\s*(?:sfn|sfnp|sfnm|harvnb|harv|harvp)\s*\|[^{}]*\|\s*language\s*=", re.IGNORECASE),
        "short-footnote templates such as {{Sfn}} do not accept |language=; remove it",
    ),
    (
        "qa_miniature_option",
        re.compile(r"\|(?:miniaturë|miniatura|mini|sinistra)(?=\||\]\])"),
        "'miniaturë'/'miniatura'/'mini'/'sinistra' are not image option aliases on sqwiki and silently drop the thumbnail frame or alignment; use |thumb| and |left|",
    ),
]


def _scan(text: str, kind: str, pattern: re.Pattern[str], message: str) -> list[ValidationIssue]:
    return [
        ValidationIssue(
            kind=kind,
            message=message,
            line_number=_line_number(text, m.start()),
            snippet=_snippet(m.group(0)),
        )
        for m in pattern.finditer(text)
    ]


_LIST_ITEM_RE = re.compile(r"^[*#]+\s+(\S.*?)\s*$")
_HEADING_LINE_RE = re.compile(r"^(={2,})\s*(.+?)\s*\1\s*$")
# Only explicitly labeled topic indexes require every entry to be linked.
_TOPIC_HEADING_RE = re.compile(
    r"^(?:shih edhe|shiko edhe|shiko gjithashtu|see also|list[ëa](?:\s+(?:e|me)\s+.+)?)$",
    re.IGNORECASE,
)


def _unlinked_list_items(text: str) -> list[ValidationIssue]:
    """Flags bullet/numbered items that are bare text inside a list of topics.

    Every entry of a list of topic links (See-also, the disease lists, ...)
    must be a link: native [[Title]] when sqwiki has the article, otherwise
    {{ill|Display|en|English Title}}. A bare item is almost always a concept
    the translator forgot to ill. Items with any markup or a sentence-ending
    period are prose or references and are left alone.
    """
    issues: list[ValidationIssue] = []
    heading = ""
    for number, line in enumerate(text.split("\n"), start=1):
        heading_match = _HEADING_LINE_RE.match(line)
        if heading_match:
            heading = heading_match.group(2).strip()
            continue
        item = _LIST_ITEM_RE.match(line)
        if not item or not _TOPIC_HEADING_RE.fullmatch(heading):
            continue
        body = item.group(1)
        # A bullet that opens with a bold term is a definition list ('''term''' — meaning), not a topic link.
        if re.search(r"[\[{<]|https?://|\|", body) or body.endswith(".") or len(body.split()) > 10 or body.startswith("'''"):
            continue
        issues.append(
            ValidationIssue(
                kind="qa_unlinked_list_item",
                message="bare text in a list of topics; link it: native [[Title]] if sqwiki has the article, "
                "otherwise {{ill|Display|en|English Title}} (never plain text in a topic list)",
                line_number=number,
                snippet=_snippet(line),
            )
        )
    return issues


_HATNOTE_LINE_RE = re.compile(r"^\{\{\s*(?:hatnote|kryesor|shih edhe|shiko edhe|main|further|see also)\b", re.IGNORECASE)


def _empty_sections(text: str, source_text: str = "") -> list[ValidationIssue]:
    """Flags a section that holds nothing but hatnotes (or nothing at all).

    NEVER let a section be delivered as a bare heading plus a "main article"
    hatnote. That is what an untranslated `{{Excerpt|Article}}` turns into:
    the harness replaces the unresolvable transclusion with a hatnote
    (layout_fixes.replace_missing_excerpts) and the section body is lost
    (found on 'Biological sex', whose `== Raporti gjinor ==` section came out
    empty). The fix is to fetch the excerpted article's lead with action=raw,
    translate it and carry its refs over (see the Excerpt rule in the
    enwiki-sqwiki-translation skill), not to leave the hatnote alone.

    A parent heading followed directly by a deeper subsection is fine.

    A section that is already hatnote-only in the source (enwiki's
    `== Further reading ==` holding just `{{Main|Bibliography of France}}`,
    `== Notable people ==` with only a `{{Main|List of people from ...}}`)
    is faithfully empty, not a stubbed Excerpt. Headings are translated, so
    they can't be matched by name; when the translation has no more empty
    sections than the source, every one is taken to be such a faithful copy
    (found on France, Philippines, Sudan, Los Angeles and Artificial
    intelligence, each held back by this check alone).
    """
    lines = text.split("\n")
    headings = [(i, len(m.group(1)), m.group(2)) for i, line in enumerate(lines) if (m := _HEADING_LINE_RE.match(line))]
    issues: list[ValidationIssue] = []
    for idx, (start, level, title) in enumerate(headings):
        next_start, next_level = (headings[idx + 1][0], headings[idx + 1][1]) if idx + 1 < len(headings) else (len(lines), 0)
        if next_level > level:
            continue
        body = [ln for ln in lines[start + 1 : next_start] if ln.strip()]
        if all(_HATNOTE_LINE_RE.match(ln.strip()) for ln in body):
            issues.append(
                ValidationIssue(
                    kind="qa_empty_section",
                    message="section has no body text, only hatnotes (or nothing); an untranslated "
                    "{{Excerpt}} was probably stubbed. Fetch the excerpted article's lead, translate it "
                    "and carry over its references instead of leaving the heading empty",
                    line_number=start + 1,
                    snippet=_snippet(lines[start]),
                )
            )
    if issues and source_text and len(issues) <= len(_empty_sections(source_text)):
        return []
    return issues


_HATNOTE_CALL_RE = re.compile(
    r"\{\{\s*(hatnote|dalloje|dablink|distinguish)\s*\|([^{}]*(?:\{\{[^{}]*\}\}[^{}]*)*)\}\}",
    re.IGNORECASE,
)


def _bare_hatnote_targets(text: str) -> list[ValidationIssue]:
    """Flags hatnotes whose target text is plain words with no link at all.

    Only the hatnotes whose parameters are link targets are checked:
    {{Kryesor|Foo}}/{{Shih|Foo}} take bare titles on purpose, while
    {{Ky artikull}}/{{About}}/{{Redirect}} take descriptive text.

    The ILL pass in hatnote_ill.py only rewrites Main/Further/See-also
    hatnotes, so a Dalloje or a free-text Hatnote list of "other uses" (the
    Desert article: "terrenin e thatë; klimën shkretinore; ...") went out with
    bare, unlinked titles. A hatnote body with no {{ill}} and no [[link]] is
    always an unfinished target; a sentence-only hatnote such as
    "Mos të ngatërrohet me..." needs a link too, so it is flagged as well.

    sqwiki's Dalloje links a positional title itself, so a target that exists
    is rewritten to `text=[[Title]]` before QA (layout_fixes.
    link_existing_dalloje_targets); a bare title still here is missing on
    sqwiki and needs an {{ill}}.
    """
    issues: list[ValidationIssue] = []
    for m in _HATNOTE_CALL_RE.finditer(text):
        body = m.group(2).strip()
        if not body or "{{" in body or "[[" in body:
            continue
        # Named parameters (text=, 1=…) are fine to strip down to their value.
        value = body.split("=", 1)[1] if re.match(r"^\w+\s*=", body) else body
        if not re.search(r"[A-Za-zÇËçë]", value):
            continue
        issues.append(
            ValidationIssue(
                kind="qa_hatnote_bare_target",
                message="hatnote target is plain text, not {{ill|Display|en|Title}} or a [[link]]; "
                "rewrite each target as {{ill}} (or a plain link when the title exists on sqwiki)",
                line_number=_line_number(text, m.start()),
                snippet=_snippet(m.group(0)),
            )
        )
    return issues


def run_qa_checks(text: str, source_text: str = "") -> list[ValidationIssue]:
    """Runs every deterministic wikiqa check over the assembled article.

    source_text, the source-language wikitext, is optional and only lets
    checks skip defects that are faithful copies of the source."""
    issues: list[ValidationIssue] = []
    for kind, pattern, message in _PATTERN_CHECKS:
        issues.extend(_scan(text, kind, pattern, message))
    issues.extend(_unlinked_list_items(text))
    issues.extend(_empty_sections(text, source_text))
    issues.extend(_bare_hatnote_targets(text))

    for m in _CITE_WEB_RE.finditer(text):
        if not _URL_RE.search(m.group(0)):
            issues.append(
                ValidationIssue(
                    kind="qa_cite_web_no_url",
                    message="{{cite web}} without |url= throws a live error; recover the url from the source "
                    "revision or the archive-url path",
                    line_number=_line_number(text, m.start()),
                    snippet=_snippet(m.group(0)),
                )
            )

    for m in _CITE_JOURNAL_RE.finditer(text):
        if not re.search(r"\|\s*journal\s*=\s*\S", m.group(0), re.IGNORECASE):
            issues.append(
                ValidationIssue(
                    kind="qa_cite_journal_no_journal",
                    message="{{cite journal}} requires a non-empty |journal= field; recover the journal title from the source",
                    line_number=_line_number(text, m.start()),
                    snippet=_snippet(m.group(0)),
                )
            )

    for m in _CITE_RE.finditer(text):
        call = m.group(0)
        if _URL_QUALIFIER_RE.search(call) and not _URL_RE.search(call):
            issues.append(
                ValidationIssue(
                    kind="qa_cite_orphan_url_qualifier",
                    message="citation has |access-date=/|archive-url=/|archive-date= but no |url= or "
                    "|chapter-url=; restore the url (it is the path after the timestamp in archive-url) "
                    "or drop the orphaned access-date",
                    line_number=_line_number(text, m.start()),
                    snippet=_snippet(call),
                )
            )

    for m in _SFNMP_RE.finditer(text):
        if len(re.findall(r"\|\s*\d*y\s*=", m.group(0))) != len(
            set(re.findall(r"\|\s*(\d*y)\s*=", m.group(0)))
        ):
            issues.append(
                ValidationIssue(
                    kind="qa_sfnmp_duplicate_param",
                    message="{{Sfnmp}} has a duplicated year parameter; a second author's surname belongs in "
                    "2last2=, a duplicate 2y= silently drops that author",
                    line_number=_line_number(text, m.start()),
                    snippet=_snippet(m.group(0)),
                )
            )

    if _HAS_REFS_RE.search(text) and not _HAS_REFLIST_RE.search(text):
        # Anchored to the last line so the repair loop hands it to the
        # final chunk, where end matter lives, instead of broadcasting.
        issues.append(
            ValidationIssue(
                kind="qa_missing_reflist",
                message="article has <ref>/{{sfn}} citations but no {{Reflist}}; add it in the references "
                "section at the end (after any Shënime section)",
                line_number=text.count("\n") + 1,
            )
        )

    return issues
