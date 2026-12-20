"""Gives hatnotes whose targets sqwiki lacks an {{ill}} link.

sqwiki's {{Shih}}, {{Kryesor}} and {{Shiko gjithashtu}} wrap each parameter
in [[...]] themselves, so a target that has no sqwiki article renders as a
bare redlink with nothing pointing at the source article (Karl Marx:
"Lexo më tepër: Kritika e ekonomisë politike dhe Ekonomia marksiste").
Passing {{ill}} as the parameter double-wraps it, so such a hatnote has to
become {{Hatnote|Label: {{ill|Display|en|Title}}}} instead.

The model only sees the Albanian titles it chose, so the English titles come
from the source's own hatnote of the same kind and size, paired by order.
"""

from __future__ import annotations

import re
from typing import Awaitable, Callable

import mwparserfromhell as mwp

# kind -> (source template names, translated template names, Albanian label)
_KINDS: dict[str, tuple[set[str], set[str], str]] = {
    "main": ({"main", "main article", "main2"}, {"kryesor", "main", "main article"}, "Artikulli kryesor"),
    "further": ({"further", "further information"}, {"shih", "further", "further information"}, "Lexo më tepër"),
    "see also": ({"see also", "seealso"}, {"shiko gjithashtu", "see also", "seealso"}, "Shih edhe"),
}

_SOURCE_KIND = {name: kind for kind, (names, _, _) in _KINDS.items() for name in names}
_TARGET_KIND = {name: kind for kind, (_, names, _) in _KINDS.items() for name in names}
_ABOUT_SOURCE_NAMES = {"about"}
_ABOUT_TARGET_NAMES = {"ky artikull", "about"}

ExistsFn = Callable[[list[str]], Awaitable[dict[str, bool]]]


def _positional(tmpl: mwp.nodes.Template) -> list[str]:
    return [str(p.value).strip() for p in tmpl.params if not p.showkey and str(p.value).strip()]


def _calls(text: str, kinds: dict[str, str]) -> list[tuple[str, mwp.nodes.Template]]:
    """Top-level hatnote calls, in order, tagged with their kind."""
    found = []
    for node in mwp.parse(text).nodes:
        if isinstance(node, mwp.nodes.Template):
            kind = kinds.get(str(node.name).strip().lower())
            if kind:
                found.append((kind, node))
    return found


def _join(links: list[str]) -> str:
    if len(links) < 2:
        return "".join(links)
    return ", ".join(links[:-1]) + " dhe " + links[-1]


async def add_ill_to_hatnotes(
    text: str, source_text: str, exists: ExistsFn, source_lang: str = "en"
) -> tuple[str, list[str]]:
    """Returns (patched_text, titles that were given an {{ill}})."""
    source_calls: dict[str, list[list[str]]] = {}
    source_about: list[list[str]] = []
    for node in mwp.parse(source_text).nodes:
        if isinstance(node, mwp.nodes.Template) and str(node.name).strip().casefold() in _ABOUT_SOURCE_NAMES:
            source_about.append(_positional(node))
    for kind, tmpl in _calls(source_text, _SOURCE_KIND):
        source_calls.setdefault(kind, []).append(_positional(tmpl))

    calls = _calls(text, _TARGET_KIND)
    about_calls = [
        node for node in mwp.parse(text).nodes
        if isinstance(node, mwp.nodes.Template)
        and str(node.name).strip().casefold() in _ABOUT_TARGET_NAMES
    ]
    # The model sometimes writes {{Hatnote|Shih edhe: Plain title}} itself;
    # nothing links those, so they get the same treatment.
    label_kind = {label.lower(): kind for kind, (_, _, label) in _KINDS.items()}
    sizes = {k: {len(p) for p in pool} for k, pool in source_calls.items()}
    plain: dict[int, list[str]] = {}
    for node in mwp.parse(text).nodes:
        if not (isinstance(node, mwp.nodes.Template) and str(node.name).strip().lower() == "hatnote"):
            continue
        pos = _positional(node)
        label, sep, body = (pos[0].partition(":") if len(pos) == 1 else ("", "", ""))
        kind = label_kind.get(label.strip().lower())
        body = body.strip()
        if not (kind and sep and body) or "{{" in body or "[[" in body:
            continue
        split = [t.strip() for t in re.split(r",\s*|\s+dhe\s+", body) if t.strip()]
        options = [[body], split]
        pick = next((o for o in options if len(o) in sizes.get(kind, ())), None)
        if pick is None:
            continue
        plain[len(calls)] = pick
        calls.append((kind, node))
    about_pairs = [
        (node, _positional(node), source_about[i])
        for i, node in enumerate(about_calls)
        if i < len(source_about)
        and len(_positional(node)) >= 3
        and len(source_about[i]) >= 3
    ]
    titles = sorted({
        t
        for i, (_, tmpl) in enumerate(calls)
        for t in (plain[i] if i in plain else _positional(tmpl))
        if "{{" not in t
    } | {
        target_args[-1]
        for _, target_args, _ in about_pairs
        if target_args[-1] and "{{" not in target_args[-1] and "[[" not in target_args[-1]
    })
    if not titles:
        return text, []
    present = await exists(titles)

    cursor: dict[str, int] = {}
    edits: list[tuple[str, str]] = []
    converted: list[str] = []
    about_edits: list[tuple[str, str]] = []
    for node, target_args, source_args in about_pairs:
        target = target_args[-1]
        if not target or "{{" in target or "[[" in target:
            continue
        original = source_args[-1]
        if present.get(target, True):
            link = f"[[{target}]]"
        else:
            link = f"{{{{ill|{target}|{source_lang}|{original}}}}}"
            converted.append(target)
        patched = mwp.parse(str(node)).filter_templates()[0]
        positional_params = [p for p in patched.params if not p.showkey]
        if not positional_params:
            continue
        positional_params[-1].value = mwp.parse(link)
        about_edits.append((str(node), str(patched)))
    for idx, (kind, tmpl) in enumerate(calls):
        targets = plain[idx] if idx in plain else _positional(tmpl)
        pool = source_calls.get(kind, [])
        # The model may already have rewritten some hatnotes as {{Hatnote}},
        # so the Nth call is not the Nth source call: take the next source
        # call of this kind with as many targets.
        start = cursor.get(kind, 0)
        match = next((i for i in range(start, len(pool)) if len(pool[i]) == len(targets)), None)
        if match is None:
            continue
        cursor[kind] = match + 1
        # A target the model already wrote as {{ill|..}} would be double-wrapped
        # by {{Shih}}/{{Kryesor}} ("[[Slums [en]]] [en]"), so it needs the
        # {{Hatnote}} form too; it is used as the link itself.
        if all(present.get(t, True) and "{{" not in t for t in targets):
            continue
        originals = pool[match]
        links = []
        for target, original in zip(targets, originals):
            if "{{" in target:
                links.append(target)
            elif present.get(target, True):
                links.append(f"[[{target}]]")
            else:
                links.append(f"{{{{ill|{target}|{source_lang}|{original}}}}}")
                converted.append(target)
        label = _KINDS[kind][2]
        edits.append((str(tmpl), f"{{{{Hatnote|{label}: {_join(links)}}}}}"))

    for old, new in about_edits + edits:
        text = text.replace(old, new, 1)
    return text, converted

