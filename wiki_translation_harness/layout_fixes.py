"""Deterministic fixes for defects the model keeps reintroducing.

* `[[{{ill|A|en|B}}|label]]` — an {{ill}} nested inside a wikilink renders as
  literal "Label [en]" text with a broken link, so it becomes
  `{{ill|A|en|B|lt=label}}`.
* A `==Heading==` glued to the paragraph above it (no blank line); MediaWiki
  renders it, but the source loses the spacing the English article has.
* `|archive-date=` that disagrees with the Wayback timestamp in
  `|archive-url=` (CS1 flags the mismatch), or is still in English format.
* `{{Excerpt|Title}}` whose target is missing on the target wiki renders
  "Page 'Title' not found".
"""

from __future__ import annotations

import re
from typing import Awaitable, Callable

import mwparserfromhell as mwp

# An optional #anchor after the {{ill}} ([[{{ill|Loudetia|en|Loudetia}}#species|Loudetia demeusei]]
# on Kinshasa) is dropped: {{ill}} has no section parameter.
_ILL_IN_LINK_RE = re.compile(
    r"\[\[(\{\{\s*ill\s*\|[^{}\[\]]*\}\})(?:#[^\[\]{}|]*)?(?:\|([^\[\]{}]*))?\]\]", re.IGNORECASE
)
_ILL_IN_LABEL_RE = re.compile(r"\[\[[^\[\]|{}]+\|(\{\{\s*ill\s*\|[^{}\[\]]*\}\})\]\]", re.IGNORECASE)
_HEADING_RE = re.compile(r"^=+[^=\n](?:.*[^=\n])?=+[ \t]*$")
_WAYBACK_RE = re.compile(r"web\.archive\.org/web/(\d{4})(\d{2})(\d{2})\d*")
_EN_DMY_RE = re.compile(r"^\s*(\d{1,2})\s+([A-Za-z]+)\.?,?\s+(\d{4})\s*$")
_EN_MDY_RE = re.compile(r"^\s*([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})\s*$")
_EN_MONTHS = {
    m[:3]: i + 1
    for i, m in enumerate(
        "january february march april may june july august september october november december".split()
    )
}
_ISO_MONTH_ONLY_RE = re.compile(r"^(\s*)(\d{4})-(0[1-9]|1[0-2])(\s*)$")
_EN_MONTH_NAMES = (
    "January February March April May June July August September October November December".split()
)
_SQ_MONTH_ONLY_RE = re.compile(r"^(\s*)([A-Za-zëË]+)(\s+\d{4})(\s*)$")
_SQ_MONTHS = {
    "janar": "January", "shkurt": "February", "mars": "March", "prill": "April", "maj": "May",
    "qershor": "June", "korrik": "July", "gusht": "August", "shtator": "September",
    "tetor": "October", "nëntor": "November", "dhjetor": "December",
}
_DATE_PARAMS = ("date", "access-date", "accessdate", "archive-date", "archivedate")

_WAYBACK_ORIGINAL_RE = re.compile(
    r"https?://web\.archive\.org/web/\d{4,14}/(?P<url>https?://[^\s|}]+)",
    re.IGNORECASE,
)
_HATNOTE_NAMES = {"main", "kryesor", "see also", "shiko gjithashtu", "shih"}
_HATNOTE_LABELS = {
    "main": "Artikulli kryesor",
    "kryesor": "Artikulli kryesor",
    "see also": "Shih edhe",
    "shiko gjithashtu": "Shih edhe",
    "shih": "Shih",
}
_SINGLE_LINK_CLOSE_RE = re.compile(r"(\[\[[^\[\]\n]*\])([^\[\]\n]|<ref\b|$)", re.IGNORECASE)
_ILL_NAMED_PARAMS = {"lt", "lang", "cat", "qid", "nolink", "display", "label"}


def fix_ill_titles_with_equals(text: str) -> tuple[str, int]:
    """Number malformed positional {{ill}} arguments containing ``=``.

    In wikitext, ``{{ill|A = B|en|C = D}}`` parses the title strings as
    named parameters. Explicit numeric keys keep those strings positional.
    """
    code = mwp.parse(text)
    changed = 0
    for template in code.filter_templates(recursive=True):
        name = str(template.name).strip().replace("_", " ").casefold()
        if name not in {"ill", "interlanguage link", "interlanguage link multi"}:
            continue
        malformed = any(
            param.showkey
            and not str(param.name).strip().isdigit()
            and str(param.name).strip().casefold() not in _ILL_NAMED_PARAMS
            and "=" not in str(param.name)
            for param in template.params
        )
        if not malformed:
            continue
        rebuilt: list[tuple[str, str, bool]] = []
        position = 0
        for param in template.params:
            param_name = str(param.name).strip()
            if param.showkey and param_name.isdigit():
                position = max(position, int(param_name))
                rebuilt.append((param_name, str(param.value), True))
            elif param.showkey and param_name.casefold() not in _ILL_NAMED_PARAMS:
                position += 1
                value = f"{param.name}={param.value}"
                rebuilt.append((str(position), value, True))
            elif not param.showkey:
                position += 1
                rebuilt.append((str(position), str(param.value), True))
            else:
                rebuilt.append((param_name, str(param.value), True))
        template.params.clear()
        for param_name, value, showkey in rebuilt:
            template.add(param_name, value, showkey=showkey)
        changed += 1
    return str(code), changed


def _month(name: str) -> int | None:
    return _EN_MONTHS.get(name.lower()[:3])


def _iso_from_english(value: str) -> str | None:
    """'22 February 2024' / 'February 22, 2024' -> ISO, else None. Month-only
    dates ('Feb 2024') are left alone: a bare YYYY-MM crashes sqwiki's CS1."""
    if m := _EN_DMY_RE.match(value):
        d, mon, y = m.groups()
        if _month(mon):
            return f"{y}-{_month(mon):02d}-{int(d):02d}"
    if m := _EN_MDY_RE.match(value):
        mon, d, y = m.groups()
        if _month(mon):
            return f"{y}-{_month(mon):02d}-{int(d):02d}"
    return None


def unnest_ill_in_wikilinks(text: str) -> tuple[str, int]:
    """`[[{{ill|A|en|B}}|label]]` / `[[{{ill|A|en|B}}]]` -> `{{ill|A|en|B|lt=label}}`;
    `[[X|{{ill|A|en|B}}]]` -> `{{ill|A|en|B}}`."""
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        count += 1
        ill, label = m.group(1), m.group(2)
        if not label or not label.strip():
            return ill
        label = label.strip()
        if re.search(r"\|\s*lt\s*=", ill):
            return ill
        inner = ill[2:-2]
        parts = inner.split("|")
        if len(parts) >= 2 and parts[1].strip() == label:
            return ill
        return "{{" + inner + "|lt=" + label + "}}"

    text = _ILL_IN_LINK_RE.sub(repl, text)
    text, n = _ILL_IN_LABEL_RE.subn(lambda m: m.group(1), text)
    return text, count + n


_ILL_CATEGORY_RE = re.compile(
    r"(\{\{\s*(?:ill|interlanguage link)\s*\|\s*)(?:category|kategoria)\s*:\s*([^|{}]+?)\s*(\|[^{}]*)\}\}",
    re.IGNORECASE,
)


def fix_ill_category_titles(text: str) -> tuple[str, int]:
    """`{{ill|Kategoria:X|en|Category:Y}}` -> `{{ill|:Kategoria:X|en|Category:Y|lt=X}}`.

    Without the leading colon MediaWiki files the page under Kategoria:X instead
    of linking it, so only "[en]" shows.
    """

    def repl(m: re.Match) -> str:
        start, name, rest = m.groups()
        if not re.search(r"\|\s*lt\s*=", rest):
            rest += f"|lt={name}"
        return f"{start}:Kategoria:{name}{rest}}}}}"

    return _ILL_CATEGORY_RE.subn(repl, text)


_DALLOJE_PREPOSITION_RE = re.compile(
    r"(\{\{\s*(?:dalloje|distinguish)\s*\|\s*text\s*=\s*)(?:me\s+|nga\s+)+", re.IGNORECASE
)


def fix_dalloje_preposition(text: str) -> tuple[str, int]:
    """`{{Dalloje|text=nga X}}` -> `{{Dalloje|text=X}}`. The template already
    prints "Mos të ngatërrohet me", so the result read "me nga X". The case of
    X is left to the translation prompt."""
    return _DALLOJE_PREPOSITION_RE.subn(r"\1", text)


def blank_line_before_headings(text: str) -> tuple[str, int]:
    """Insert an empty line before a heading whose previous line is neither
    blank nor itself a heading. Skips <!-- comments --> and <pre>/<nowiki>."""
    lines = text.split("\n")
    out: list[str] = []
    added = 0
    in_block = False
    for line in lines:
        if re.search(r"<(pre|nowiki|syntaxhighlight|source)\b[^>]*>(?!.*</\1>)", line, re.IGNORECASE):
            in_block = True
        if not in_block and out and _HEADING_RE.match(line):
            prev = out[-1]
            if prev.strip() and not _HEADING_RE.match(prev) and not prev.rstrip().endswith("-->"):
                out.append("")
                added += 1
        if in_block and re.search(r"</(pre|nowiki|syntaxhighlight|source)>", line, re.IGNORECASE):
            in_block = False
        out.append(line)
    return "\n".join(out), added


def fix_archive_dates(text: str) -> tuple[str, int]:
    """In citation templates: set |archive-date= to the Wayback timestamp's
    date, and convert English-format |date=/|access-date=/|archive-date=
    values to ISO (an English month name makes sqwiki's CS1 flag the
    citation as having an automatically translated date)."""
    code = mwp.parse(text)
    fixed = 0
    for tmpl in code.filter_templates(recursive=True):
        name = str(tmpl.name).strip().lower()
        is_cite = name.startswith("cite") or name == "citation"
        for pname in _DATE_PARAMS:
            if not tmpl.has(pname):
                continue
            param = tmpl.get(pname)
            raw = str(param.value)
            current = raw.strip()
            iso = None
            if is_cite and pname in ("archive-date", "archivedate") and tmpl.has("archive-url"):
                wb = _WAYBACK_RE.search(str(tmpl.get("archive-url").value))
                if wb:
                    iso = "-".join(wb.groups())
            if iso is None and is_cite:
                iso = _iso_from_english(current)
            # Month-only dates crash any template that feeds |date= to #time
            # ({{Citim i duhur|date=Shtator 2023}} as much as a cite template),
            # so the English-form restoration applies to every template.
            if iso is None and (sq := _SQ_MONTH_ONLY_RE.match(raw)) and sq.group(2).lower() in _SQ_MONTHS:
                # An Albanian month name in a month-only date crashes CS1; restore the English form.
                param.value = f"{sq.group(1)}{_SQ_MONTHS[sq.group(2).lower()]}{sq.group(3)}{sq.group(4)}"
                fixed += 1
                continue
            if iso is None and (im := _ISO_MONTH_ONLY_RE.match(raw)):
                # A bare YYYY-MM crashes CS1; restore the English 'Month YYYY' form.
                param.value = f"{im.group(1)}{_EN_MONTH_NAMES[int(im.group(3)) - 1]} {im.group(2)}{im.group(4)}"
                fixed += 1
                continue
            if iso and iso != current:
                param.value = iso + raw[len(raw.rstrip()):]
                fixed += 1
    return str(code), fixed


def fix_common_qa_markup(text: str) -> tuple[str, int]:
    """Repair deterministic QA defects that the translation model repeatedly
    reintroduces.

    This deliberately handles only mechanical transformations.  It does not
    invent citation facts: when an archive URL contains its original URL we
    restore that URL; otherwise invalid archive/access-date qualifiers are
    removed from the citation.  Hatnotes are rewritten into sqwiki's generic
    ``Hatnote`` form when the model nested ``{{ill}}``/wikilinks in a wrapper
    template, which sqwiki's wrapper templates do not accept.
    """
    fixed = 0

    # A frequent one-character model failure is ``[[target|label]``.  Only
    # touch the unambiguous case where the article has exactly one fewer
    # closing link delimiter and the candidate contains no nested link.
    if text.count("[[") == text.count("]]" ) + 1:
        text, n = _SINGLE_LINK_CLOSE_RE.subn(lambda m: m.group(1) + "]" + m.group(2), text)
        fixed += n

    # A Markdown code fence line (```, ```wikitext) is chat formatting the
    # model wrapped around a chunk; it renders as literal backticks (found in
    # 21 saved articles).
    text, n = re.subn(r"^```[\w-]*[ \t]*\n?", "", text, flags=re.MULTILINE)
    fixed += n

    # ``{{Shih edhe}}`` is an English-ish model invention; the target wiki's
    # established wrapper is ``{{Shiko gjithashtu}}``.
    text, n = re.subn(r"\{\{\s*Shih edhe\s*(?=\|)", "{{Shiko gjithashtu", text, flags=re.IGNORECASE)
    fixed += n

    try:
        code = mwp.parse(text)
        for tmpl in list(code.filter_templates(recursive=True)):
            name = str(tmpl.name).strip().casefold()
            if name not in _HATNOTE_NAMES:
                continue
            values = [str(param.value).strip() for param in tmpl.params]
            if not any("{{ill" in value.casefold() or "[[" in value for value in values):
                continue
            label = _HATNOTE_LABELS.get(name, "Shih edhe")
            body = " dhe ".join(value for value in values if value)
            replacement = mwp.parse(f"{{{{Hatnote|{label}: {body}}}}}")
            code.replace(tmpl, replacement)
            fixed += 1
        text = str(code)
    except Exception:
        # An article with an unrelated unbalanced delimiter may not parse
        # cleanly.  Leave it for the structural repair path rather than
        # risking a broad regex rewrite.
        pass

    # Repair citations whose archive metadata survived translation but whose
    # real URL was dropped.  A citation with no recoverable URL cannot retain
    # these qualifiers without producing a live CS1 error.
    try:
        code = mwp.parse(text)
        for tmpl in code.filter_templates(recursive=True):
            name = str(tmpl.name).strip().casefold()
            if not (name.startswith("cite") or name == "citation"):
                continue
            has_url = any(
                tmpl.has(p) and str(tmpl.get(p).value).strip()
                for p in ("url", "chapter-url", "entry-url", "contribution-url", "section-url")
            )
            if has_url or not any(tmpl.has(p) for p in ("archive-url", "archive-date", "access-date")):
                continue
            archive = str(tmpl.get("archive-url").value) if tmpl.has("archive-url") else ""
            match = _WAYBACK_ORIGINAL_RE.search(archive)
            if match:
                tmpl.add("url", match.group("url"), before=0)
                fixed += 1
            else:
                for param in ("archive-url", "archive-date", "access-date"):
                    if tmpl.has(param):
                        tmpl.remove(param)
                        fixed += 1
        text = str(code)
    except Exception:
        pass

    return text, fixed


_AS_OF_RE = re.compile(r"\{\{\s*as of\s*\|([^{}]*)\}\}", re.IGNORECASE)
_AS_OF_DATE_RE = re.compile(
    r"^\s*(?:(\d{1,2})\s+)?([^\W\d_]+)\.?(?:\s+(\d{1,2})\s*,)?\s+(\d{4})\s*$"
    r"|^\s*(\d{4})\s+([^\W\d_]+)\s*$"
)


def _as_of_month(name: str) -> int | None:
    """English month name/abbreviation, or an Albanian one (bare or
    definite: 'qershor'/'qershori'), as the model sometimes translates the
    month inside {{As of|qershor 2023}}."""
    lower = name.lower()
    for candidate in (lower, lower[:-1] if lower.endswith("i") else lower):
        if candidate in _SQ_MONTHS:
            return _EN_MONTH_NAMES.index(_SQ_MONTHS[candidate]) + 1
    return _month(name)
_SQ_MONTH_NOM = "janari shkurti marsi prilli maji qershori korriku gushti shtatori tetori nëntori dhjetori".split()
_TRAILING_NOISE_RE = re.compile(
    r"(?:\s|<ref[^>]*/>|<ref[^>]*>(?:(?!</ref>).)*</ref>|\{\{\s*sfn\|[^{}]*\}\})+\Z", re.IGNORECASE | re.DOTALL
)


def fix_as_of(text: str) -> tuple[str, int]:
    """sqwiki's {{As of}} breaks whenever a month is given: its category
    branch runs #time on an Albanian month name, so every month (number,
    English or Albanian name) renders "Gabim shprehjeje: Operator i papritur
    <" and "Gabim: Nevojitet vit, muaj, datë e vlefshme"; `lang=` is also an
    unknown parameter. Year-only calls are fine, so a dated call becomes
    `{{As of|YEAR|alt=që nga prilli 2021}}`, keeping the month in the text."""
    fixed = 0

    def repl(m: re.Match) -> str:
        nonlocal fixed
        raw = m.group(1).split("|")
        pos = [x.strip() for x in raw if "=" not in x]
        named = [(x.split("=", 1)[0].strip(), x.split("=", 1)[1].strip()) for x in raw if "=" in x]
        year = day = mon = None
        if pos and pos[0].isdigit():
            year = pos[0]
            if len(pos) > 1 and pos[1]:
                mon = int(pos[1]) if pos[1].isdigit() else _as_of_month(pos[1])
            if len(pos) > 2 and pos[2].isdigit():
                day = int(pos[2])
        elif pos and (dm := _AS_OF_DATE_RE.match(pos[0])):
            if dm.group(5):
                year, mon = dm.group(5), _as_of_month(dm.group(6))
            else:
                year, mon = dm.group(4), _as_of_month(dm.group(2))
                day = int(dm.group(1) or dm.group(3) or 0) or None
        else:
            return m.group(0)
        if not mon or not 1 <= mon <= 12 or any(k == "alt" for k, _ in named):
            mon = None
        keep = [(k, v) for k, v in named if k != "lang"]
        if mon is None and len(keep) == len(named) and len(pos) == 1:
            return m.group(0)
        fixed += 1
        if mon is None:
            parts = [year] + [f"{k}={v}" for k, v in keep]
            return "{{As of|" + "|".join(parts) + "}}"
        before = _TRAILING_NOISE_RE.sub("", m.string[max(0, m.start() - 1500): m.start()])
        lower = any(k == "lc" and v.lower() in ("y", "yes", "on", "1", "true") for k, v in keep)
        start = (not before or before[-1] in ".!?\n:") and not lower
        label = ("Që" if start else "që") + " nga " + (f"{day} " if day else "") + f"{_SQ_MONTH_NOM[mon - 1]} {year}"
        parts = [year, f"alt={label}"] + [f"{k}={v}" for k, v in keep if k != "lc"]
        return "{{As of|" + "|".join(parts) + "}}"

    return _AS_OF_RE.sub(repl, text), fixed


_DATE_AND_AGE_RE = re.compile(r"\{\{\s*((?:birth|death) date and age)\s*\|([^{}]*)\}\}", re.IGNORECASE)


def fix_date_and_age_order(text: str) -> tuple[str, int]:
    """sqwiki's {{birth date and age}} and {{death date and age}} take
    day|month|year, the reverse of enwiki: `{{death date and age|1945|4|12|
    1882|1|30}}` renders "Gabim: Nevojitet datë e vlefshme vdekjeje" while
    `|12|4|1945|30|1|1882` renders "12 prill 1945 (63 vjeç)" (confirmed
    with action=parse 2026-12-07; found on Franklin D. Roosevelt, Frida Kahlo
    and Margaret Hamilton). A call whose first positional parameter is a
    year has each year|month|day triple reversed; named parameters such as
    df= are kept."""
    fixed = 0

    def repl(m: re.Match) -> str:
        nonlocal fixed
        parts = m.group(2).split("|")
        pos = [i for i, x in enumerate(parts) if "=" not in x]
        values = [parts[i].strip() for i in pos]
        if not values or not re.fullmatch(r"\d{3,4}", values[0]) or len(values) % 3 or not all(v.isdigit() for v in values):
            return m.group(0)
        reordered = []
        for k in range(0, len(values), 3):
            y, mo, d = values[k : k + 3]
            reordered += [d, mo, y]
        for i, v in zip(pos, reordered):
            parts[i] = v
        fixed += 1
        return "{{" + m.group(1) + "|" + "|".join(parts) + "}}"

    return _DATE_AND_AGE_RE.sub(repl, text), fixed


_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_PURE_NUMBER_RE = re.compile(r"^[\d.,\s\u00a0\u202f]*\d[\d.,\s\u00a0\u202f]*$")


def _infobox_param_values(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for tmpl in mwp.parse(text).filter_templates(recursive=False):
        if not str(tmpl.name).strip().casefold().startswith("infobox"):
            continue
        for param in tmpl.params:
            values.setdefault(str(param.name).strip(), str(param.value).strip())
    return values


def restore_numeric_infobox_params(text: str, source_text: str) -> tuple[str, int]:
    """Infobox numbers localized into Albanian format break the infobox:
    `|Gini = 27,6` renders "Error: Invalid Gini value", `|HDI = 0,763`
    "Invalid HDI value", and `|area_km2 = 1.648.195` is read as 1.648 km²
    by the density arithmetic (found on Argentina, Iran, Mexico, Sudan,
    Philippines, Poland, Algeria and Hong Kong). Every infobox parameter
    whose source value is a bare number gets that value back when the
    translation holds the same digits with different separators. A changed
    number is left alone: it may be a deliberate update."""
    source_values = {k: _COMMENT_RE.sub("", v).strip() for k, v in _infobox_param_values(source_text).items()}
    if not source_values:
        return text, 0
    code = mwp.parse(text)
    fixed = 0
    for tmpl in code.filter_templates(recursive=False):
        if not str(tmpl.name).strip().casefold().startswith("infobox"):
            continue
        for param in tmpl.params:
            src = source_values.get(str(param.name).strip())
            raw = str(param.value)
            # A trailing <!--number only--> comment (Cuba's Gini) is kept but not compared.
            value = _COMMENT_RE.sub("", raw).strip()
            if not src or value == src or not _PURE_NUMBER_RE.match(src) or not _PURE_NUMBER_RE.match(value):
                continue
            if re.sub(r"\D", "", value) != re.sub(r"\D", "", src):
                continue
            param.value = raw.replace(value, src, 1)
            fixed += 1
    return str(code), fixed


async def link_existing_dalloje_targets(
    text: str, existing_pages: Callable[[list[str]], Awaitable[dict[str, bool]]]
) -> tuple[str, int]:
    """`{{Dalloje|Title}}` whose titles all exist on the target wiki becomes
    `{{Dalloje|text=[[A]] ose [[B]]}}`. sqwiki's Dalloje links a positional
    title itself, so the rendered page is the same, but the bare form is
    indistinguishable from a missing, unlinked target and was flagged by
    qa_hatnote_bare_target on Capital punishment and Philippines, holding
    finished articles back. Missing titles are left for the QA check."""
    code = mwp.parse(text)
    calls = []
    for tmpl in code.filter_templates(recursive=False):
        if str(tmpl.name).strip().casefold() not in ("dalloje", "distinguish"):
            continue
        if any(p.showkey for p in tmpl.params):
            continue
        titles = [str(p.value).strip() for p in tmpl.params]
        if titles and all(t and "{{" not in t and "[[" not in t for t in titles):
            calls.append((tmpl, titles))
    if not calls:
        return text, 0
    exists = await existing_pages(sorted({t for _, titles in calls for t in titles}))
    fixed = 0
    for tmpl, titles in calls:
        if not all(exists.get(t) for t in titles):
            continue
        links = " ose ".join(f"[[{t}]]" for t in titles)
        code.replace(tmpl, f"{{{{{str(tmpl.name).strip()}|text={links}}}}}")
        fixed += 1
    return str(code), fixed


def _cite_tweet_to_cite_web(tmpl) -> None:
    """In place: {{cite tweet|user=U|number=N|...}} -> {{cite web|url=https://twitter.com/U/status/N|website=X (Twitter)|...}}."""
    user = str(tmpl.get("user").value).strip() if tmpl.has("user") else ""
    number = str(tmpl.get("number").value).strip() if tmpl.has("number") else ""
    tmpl.name = "cite web"
    if not (tmpl.has("url") and str(tmpl.get("url").value).strip()) and user and number:
        tmpl.add("url", f"https://twitter.com/{user}/status/{number}", before=tmpl.params[0] if tmpl.params else None)
    if user and not tmpl.has("author"):
        tmpl.add("author", f"@{user}")
    for param in ("user", "number", "retweet", "link", "author-link"):
        if tmpl.has(param) and param != "author-link":
            tmpl.remove(param)
    if not tmpl.has("website"):
        tmpl.add("website", "X (Twitter)")


_PUSHPIN_PARAMS = ("pushpin_map", "map_type", "location_map")


async def prune_missing_pushpin_maps(
    text: str, existing_pages: Callable[[list[str]], Awaitable[dict[str, bool]]]
) -> tuple[str, int]:
    """`|pushpin_map = West Bengal#India#Asia` tries each map in turn, but
    sqwiki's Module:Location map throws "Unable to find the specified
    location map definition" on the first one whose data page is missing
    instead of falling through (Kolkata, Lagos: no India, West Bengal,
    Nigeria or Nigeria Lagos maps on sqwiki; Asia and Africa exist). Missing
    alternatives are dropped; if none exists the value is emptied, which
    hides the map."""
    code = mwp.parse(text)
    targets = []
    for tmpl in code.filter_templates(recursive=False):
        if not str(tmpl.name).strip().casefold().startswith("infobox"):
            continue
        for pname in _PUSHPIN_PARAMS:
            if tmpl.has(pname):
                raw = str(tmpl.get(pname).value)
                names = [n.strip() for n in raw.split("#") if n.strip()]
                if names and all("{" not in n and "[" not in n for n in names):
                    targets.append((tmpl.get(pname), raw, names))
    if not targets:
        return text, 0
    pages = sorted({f"Moduli:Location map/data/{n}" for _, _, names in targets for n in names})
    exists = await existing_pages(pages)
    fixed = 0
    for param, raw, names in targets:
        kept = [n for n in names if exists.get(f"Moduli:Location map/data/{n}")]
        if kept == names:
            continue
        param.value = raw[: len(raw) - len(raw.lstrip())] + "#".join(kept) + raw[len(raw.rstrip()) :]
        fixed += 1
    return str(code), fixed

_MARRIAGE_END_SQ = {"died": "vdekur", "d": "vdekur", "div": "u divorcuan", "divorced": "u divorcuan",
                    "sep": "u ndanë", "separated": "u ndanë", "annulled": "u anulua"}


def replace_templates_with_missing_helpers(text: str) -> tuple[str, int]:
    """Writes out sqwiki templates whose helpers are missing on sqwiki, so they
    render a red "Stampa:..." link inside the visible text (confirmed with
    action=parse 2026-12-07):

    * `{{ProQuest|307230206}}` calls the missing Stampa:Catalog lookup link
      (seven redlinks on Washington, D.C.) -> an external ProQuest link;
    * `{{Fjalë për fjalë|X}}` / `{{lit|X}}` / `{{literally|X}}` call the
      missing Stampa:Thinsp and Stampa:Gloss (Zoroastrianism) ->
      `fjalë për fjalë "X"`;
    * `{{marriage|Name|1479|1484|end=died}}` calls the missing
      Stampa:Abbreviation for its "m." label whenever a year is given
      (Christopher Columbus) -> `Name (m. 1479; vdekur 1484)`.

    Templates missing or broken on sqwiki outright are written out the same way:

    * `{{cite tweet}}` throws on every use -> `{{cite web}}` with the tweet URL
      (Lagos);
    * `{{En icon}}`-style `{{xx icon}}` is missing -> `{{Ikonë gjuha|xx}}` (Cuba);
    * `{{not a typo|X}}` is missing -> X (Free content).
    """
    code = mwp.parse(text)
    fixed = 0
    for tmpl in list(code.filter_templates(recursive=True)):
        name = str(tmpl.name).strip().casefold()
        positional = [str(p.value).strip() for p in tmpl.params if not p.showkey]
        replacement = None
        if name == "cite tweet":
            _cite_tweet_to_cite_web(tmpl)
            fixed += 1
            continue
        if (icon := re.fullmatch(r"([a-z]{2,3}) icon", name)) and not tmpl.params:
            replacement = f"{{{{Ikonë gjuha|{icon.group(1)}}}}}"
        elif name in ("not a typo", "notatypo", "proper name", "sic?") and positional:
            replacement = "".join(positional)
        elif name == "proquest" and positional:
            replacement = f"[https://www.proquest.com/docview/{positional[0]} ProQuest {positional[0]}]"
        elif name in ("fjalë për fjalë", "lit", "literally", "lit.") and positional:
            replacement = "fjalë për fjalë " + " ose ".join(f'"{v}"' for v in positional if v)
        elif name == "marriage" and len(positional) >= 2 and positional[1]:
            label = f"m. {positional[1]}"
            if len(positional) >= 3 and positional[2]:
                end = str(tmpl.get("end").value).strip().casefold() if tmpl.has("end") else ""
                label += f"; {_MARRIAGE_END_SQ[end]} {positional[2]}" if end in _MARRIAGE_END_SQ else f"–{positional[2]}"
            replacement = f"{positional[0]} ({label})"
        if replacement is None:
            continue
        try:
            code.replace(tmpl, replacement)
        except ValueError:
            continue
        fixed += 1
    return str(code), fixed


_AGE_RE = re.compile(r"\{\{\s*age in years and days(?: nts)?\s*\|([^{}]*)\}\}", re.IGNORECASE)


def expand_age_templates(text: str) -> tuple[str, int]:
    """sqwiki's {{Age in years and days (nts)}} renders "Gabim: Nevojitet vit,
    muaj, datë e vlefshme" for every input, so a two-date call becomes the
    plain text "X vjet, Y ditë"; an open-ended one (still in office) is dropped."""
    import datetime as dt

    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        args = [a.strip() for a in m.group(1).split("|")]
        if not all(a.isdigit() for a in args):
            return m.group(0)
        nums = [int(a) for a in args]
        count += 1
        if len(nums) != 6:
            return ""
        a, b = dt.date(*nums[:3]), dt.date(*nums[3:])
        years = b.year - a.year - ((b.month, b.day) < (a.month, a.day))
        try:
            anniv = a.replace(year=a.year + years)
        except ValueError:  # 29 February
            anniv = a.replace(year=a.year + years, day=28)
        days = (b - anniv).days
        parts = ([f"{years} vjet"] if years else []) + ([f"{days} ditë"] if days or not years else [])
        return ", ".join(parts)

    return _AGE_RE.sub(repl, text), count


_BROKEN_WAYBACK_RE = re.compile(
    r"(?:https?://web\.archive\.org/web/(?P<y>\d{4})[/-](?P<m>\d{2})[/-](?:(?P=y)-(?P=m)-)?(?P<d>\d{2})/?(?P<t>\d{6})/)+"
    r"(?=https?://)"
)


def fix_wayback_urls(text: str) -> tuple[str, int]:
    """The model sometimes splits a Wayback timestamp into path segments
    (`web/2020/01/2020-01-29133126/`, `web/2020-05-16/052110/`) and repeats the
    prefix; CS1 then flags "archive-url is malformed: timestamp"."""
    return _BROKEN_WAYBACK_RE.subn(
        lambda m: f"https://web.archive.org/web/{m['y']}{m['m']}{m['d']}{m['t']}/", text
    )


def fix_cs1_agency(text: str) -> tuple[str, int]:
    """sqwiki's CS1 ignores |agency= ("Parametri i panjohur"); fold it into
    |publisher= so the wire service is still shown."""
    code = mwp.parse(text)
    fixed = 0
    for tmpl in code.filter_templates(recursive=True):
        name = str(tmpl.name).strip().lower()
        if not (name.startswith("cite") or name == "citation") or not tmpl.has("agency"):
            continue
        agency = str(tmpl.get("agency").value).strip()
        if tmpl.has("publisher") and str(tmpl.get("publisher").value).strip():
            pub = str(tmpl.get("publisher").value).strip()
            if agency and agency.lower() not in pub.lower():
                tmpl.get("publisher").value = f"{agency}; {pub}" + (" " if str(tmpl.get("publisher").value).endswith(" ") else "")
            tmpl.remove("agency")
        else:
            tmpl.get("agency").name = "publisher" if not tmpl.has("publisher") else "agency"
            if tmpl.has("agency"):
                tmpl.remove("agency")
        fixed += 1
    return str(code), fixed


_REDIRECT_HATNOTE_RE = re.compile(
    r"^[ \t]*\{\{\s*redirect[\w -]*\|(?:[^{}]|\{\{[^{}]*\}\})*\}\}[ \t]*\n?", re.IGNORECASE | re.MULTILINE
)


def remove_redirect_hatnotes(text: str) -> tuple[str, int]:
    """sqwiki does not want {{Redirect|UN|…|UN (kthjellim)}}-style hatnotes
    ({{Redirect}}, {{Redirect2}}, {{Redirect-distinguish}}, …); drop them."""
    return _REDIRECT_HATNOTE_RE.subn("", text)


_DAB_TITLE_RE = re.compile(
    r"\((?:disambiguation|kthjellim|shumëkuptim\w*|kuptime të tjera|kthim te kuptimi|zgjidhje drejtshkrimore)\)",
    re.IGNORECASE,
)
_OTHER_USES_RE = re.compile(r"përdorim(?:e|et)?(?: të| e)? tjer[aë]|\bother uses\b", re.IGNORECASE)
_DAB_PAGE_RE = re.compile(r"\{\{\s*(?:r )?kthjellim\b|^\s*#(?:RIDREJTO|REDIRECT)", re.IGNORECASE | re.MULTILINE)
_DAB_LINK_RE = re.compile(r"\[\[([^\[\]|]*)(?:\|([^\[\]]*))?\]\]")
_DAB_ILL_RE = re.compile(r"\{\{\s*ill\s*\|((?:[^{}]|\{\{!\}\})*)\}\}", re.IGNORECASE)
_DAB_CONNECTORS = frozenset({"dhe", "and"})


def _is_dab(value: str) -> bool:
    return bool(_DAB_TITLE_RE.search(value) or _OTHER_USES_RE.search(value))


def _split_clauses(body: str) -> list[str]:
    """Split hatnote text after a top-level "." or ";" (not inside links/templates)."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(body):
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
        elif not depth and char in ".;" and body[i + 1 : i + 2] in ("", " "):
            parts.append(body[start : i + 1])
            start = i + 1
    parts.append(body[start:])
    return [part.strip() for part in parts if part.strip()]


def _clean_hatnote(tmpl) -> str | None:
    """Return None to leave `tmpl` alone, "" to delete it, else its new source."""
    name = str(tmpl.name).strip().casefold()
    positional = [str(p.value).strip() for p in tmpl.params if not p.showkey]
    named = [str(p).strip() for p in tmpl.params if p.showkey]
    head = str(tmpl.name).strip()

    def build(args: list[str]) -> str:
        return "{{" + "|".join([head, *args, *named]) + "}}"

    if name.startswith("other uses") or name in {"përdorime të tjera", "tjetër përdorim"}:
        return ""
    if name in {"about", "ky artikull", "ky artikulli"}:
        if any(p.showkey and str(p.name).strip().isdigit() for p in tmpl.params):
            return None
        if not positional:
            return ""
        kept, i = [], 1
        while i < len(positional):
            use, pages, i = positional[i], positional[i + 1 : i + 2], i + 2
            while i + 1 < len(positional) and positional[i].casefold() in _DAB_CONNECTORS:
                pages.append(positional[i + 1])
                i += 2
            real = [page for page in pages if not _is_dab(page)]
            if _is_dab(use) or (pages and not real):
                continue
            kept.append(use)
            for n, page in enumerate(real):
                kept += ([positional[i - 2]] if n else []) + [page]
        # A bare {{About|x}} still links "x (kthjellim)", so it goes too.
        if not kept:
            return ""
        new = [positional[0], *kept]
        return None if new == positional else build(new)
    if name in {"for", "dalloje", "distinguish", "shih", "kryesor", "shiko gjithashtu"}:
        if not positional:
            return "" if any(_is_dab(n) for n in named) else None
        lead = positional[:1] if name == "for" else []
        rest = positional[len(lead) :]
        real = [v for v in rest if not _is_dab(v) and v.casefold() not in _DAB_CONNECTORS]
        if not any(_is_dab(v) for v in positional):
            return None
        return "" if not real or any(_is_dab(v) for v in lead) else build(lead + real)
    if name == "hatnote" and len(positional) == 1:
        clauses = _split_clauses(positional[0])
        kept = [c for c in clauses if not _is_dab(c)]
        if len(kept) == len(clauses):
            return None
        kept = [c for c in kept if "ridrejt" not in c]
        # What is left must still point somewhere.
        if not any("[[" in c or "{{" in c for c in kept):
            return ""
        return build([" ".join(kept).rstrip(";")])
    return None


def remove_disambiguation_links(text: str) -> tuple[str, int]:
    """sqwiki editors delete links to disambiguation pages: drop "other uses"
    hatnotes (keeping any real targets beside them), "* X (kthjellim)" list
    lines, and unlink such links in prose. Disambiguation pages themselves are
    left alone."""
    if _DAB_PAGE_RE.search(text):
        return text, 0
    count = 0
    code = mwp.parse(text)
    for tmpl in list(code.filter_templates(recursive=True)):
        new = _clean_hatnote(tmpl)
        if new is None:
            continue
        marker = "\uE000" if not new else new
        code.replace(tmpl, marker)
        count += 1
    # A deleted hatnote takes its own line with it.
    text = re.sub(r"(?m)^[ \t]*\uE000[ \t]*\n", "", str(code)).replace("\uE000", "")
    # An emptied group renders "no hatnotes detected" at the top of the page.
    text = re.sub(r"(?i)\{\{\s*hatnote group\s*(?:\|\s*)?\}\}[ \t]*\n?", "", text)

    def ill_label(m: re.Match) -> str | None:
        args = m.group(1).split("|")
        if not _DAB_TITLE_RE.search(m.group(1)):
            return None
        labels = [a.split("=", 1)[1] for a in args if a.strip().startswith("lt=")]
        return (labels[0] if labels else args[0]).strip()

    def link_label(m: re.Match) -> str | None:
        if not _DAB_TITLE_RE.search(m.group(1)):
            return None
        return (m.group(2) or m.group(1).lstrip(":")).strip()

    lines = []
    for line in text.split("\n"):
        if line.startswith("*"):
            item = line.lstrip("*: ").strip()
            whole = _DAB_ILL_RE.fullmatch(item) or _DAB_LINK_RE.fullmatch(item)
            if whole and _DAB_TITLE_RE.search(whole.group(0)):
                count += 1
                continue
        for pattern, label in ((_DAB_ILL_RE, ill_label), (_DAB_LINK_RE, link_label)):

            def repl(m: re.Match, label=label) -> str:
                nonlocal count
                new = label(m)
                if new is None:
                    return m.group(0)
                count += 1
                return _DAB_TITLE_RE.sub("", new).strip()

            line = pattern.sub(repl, line)
        lines.append(line)
    return "\n".join(lines), count


_PROJECT_FURNITURE_NAMES = frozenset(
    {
        "other uses",
        "pp-vandalism",
        "pp-semi-indef",
        # enwiki spelling/date-format maintenance tags; meaningless on sqwiki.
        "use british english",
        "use american english",
        "use canadian english",
        "use australian english",
        "use dmy dates",
        "use mdy dates",
        # sqwiki's Portal: namespace is empty, so every {{Portal|...}} (and its
        # sister templates) renders only red links; drop rather than ship them.
        "portal",
        "portal bar",
        "portale",
        "portali",
        "portal/livadhi",
    }
)


def remove_project_furniture(text: str) -> tuple[str, int]:
    """Remove English-Wikipedia-only maintenance/disambiguation templates.

    ``{{Other uses}}``, ``{{Pp-vandalism}}``, ``{{Pp-semi-indef}}`` and the
    ``{{Use British English}}``/``{{Use dmy dates}}`` family are
    page-management furniture, not article content, and do not belong in translated sqwiki articles.
    Remove them by template name so harmless whitespace or parameters (such
    as ``|small=yes``) do not prevent the cleanup.
    """
    code = mwp.parse(text)
    removed = 0
    for tmpl in list(code.filter_templates(recursive=False)):
        name = str(tmpl.name).strip().casefold()
        if name in _PROJECT_FURNITURE_NAMES:
            code.remove(tmpl)
            removed += 1
    return str(code), removed


_EXCERPT_RE = re.compile(r"\{\{\s*Excerpt\s*\|([^|{}]+)(?:\|[^{}]*)?\}\}", re.IGNORECASE)


async def replace_missing_excerpts(
    text: str,
    exists: Callable[[list[str]], Awaitable[dict[str, bool]]],
    source_text: str,
    source_lang: str = "en",
) -> tuple[str, list[str]]:
    """Replace `{{Excerpt|T}}` with a hatnote `{{ill}}` when T is missing on
    the target wiki. The model often 'translates' T into a title that does
    not exist, so the Nth Excerpt is first matched back to the Nth source
    Excerpt to recover the real source title for the {{ill}}.

    WARNING: this only swaps the transclusion for a hatnote; it does NOT
    bring the excerpted text over, so the section is left with no body.
    qa.py (`qa_empty_section`) flags that outcome and the translation skill
    requires the excerpt's lead to be fetched and translated. Never treat the
    hatnote as the finished section (see 'Biological sex' / Raporti gjinor)."""
    source_titles = [m.group(1).strip() for m in _EXCERPT_RE.finditer(source_text)]
    matches = list(_EXCERPT_RE.finditer(text))
    if not matches:
        return text, []
    titles = sorted({m.group(1).strip() for m in matches})
    present = await exists(titles)
    replaced: list[str] = []
    for i in reversed(range(len(matches))):
        m = matches[i]
        target = m.group(1).strip()
        if present.get(target, False):
            continue
        original = source_titles[i] if len(source_titles) == len(matches) else target
        if present.get(original, False):
            new = m.group(0).replace(target, original, 1)
        else:
            new = f"{{{{Hatnote|Artikulli kryesor: {{{{ill|{target}|{source_lang}|{original}}}}}}}}}"
            replaced.append(original)
        text = text[: m.start()] + new + text[m.end():]
    return text, replaced
