"""Keeps the lead image when the template that carries it does not exist on
the target wiki.

English sidebars and infoboxes such as {{General geometry}} often have no
sqwiki counterpart, so they are dropped and the article loses its lead image.
Before translation, the image and its caption are written into the source lead
as an ordinary file link, so the caption is translated with the text around it.
"""

from __future__ import annotations

import re

import mwparserfromhell as mwp

from wiki_translation_harness.mediawiki import MediaWikiClient, MediaWikiError

_FIRST_HEADING_RE = re.compile(r"^==", re.MULTILINE)
_HIDDEN_RE = re.compile(r"<!--.*?-->|<ref[^>]*/>|<ref[^>]*>.*?</ref>|https?://[^\s|}\]]+", re.DOTALL)
_IMAGE_EXT = r"\.(?:jpe?g|png|gif|svg|tiff?|webp)\b"
_HAS_IMAGE_RE = re.compile(_IMAGE_EXT, re.IGNORECASE)
_FILE_NAME_RE = re.compile(
    r"(?:\[\[\s*(?:File|Image)\s*:\s*)?([^|\[\]{}<>=:\n]+" + _IMAGE_EXT + ")", re.IGNORECASE
)
_IMAGE_PARAMS = ("image", "image1")
_CAPTION_PARAMS = ("caption", "image_caption", "image caption", "caption1")


def _lead(text: str) -> str:
    return _FIRST_HEADING_RE.split(text, maxsplit=1)[0]


def _header_templates(source_text: str) -> list:
    """Top-level templates above the opening sentence (its bolded title)."""
    templates = []
    for node in mwp.parse(_lead(source_text), skip_style_tags=True).nodes:
        if isinstance(node, mwp.nodes.Template):
            templates.append(node)
        elif "'''" in str(node):
            break
    return templates


def _param(tmpl, names: tuple[str, ...]) -> str:
    for name in names:
        if tmpl.has(name):
            value = mwp.parse(str(tmpl.get(name).value), skip_style_tags=True)
            for comment in value.filter_comments():
                value.remove(comment)
            if str(value).strip():
                return " ".join(str(value).split())
    return ""


def _image_in(wikitext: str) -> tuple[str, str] | None:
    """(file name, caption) of the first template that names an image."""
    for tmpl in mwp.parse(wikitext, skip_style_tags=True).filter_templates():
        match = _FILE_NAME_RE.match(_param(tmpl, _IMAGE_PARAMS))
        if match:
            caption = _param(tmpl, _CAPTION_PARAMS)
            # A caption built from the template's own parameters means nothing here.
            return match.group(1).strip(), "" if "{{{" in caption else caption
    return None


def _insert(text: str, filename: str, caption: str) -> str:
    """Put the image on its own line just above the opening sentence."""
    image = f"[[File:{filename}|thumb{'|' + caption if caption else ''}]]\n"
    opening = re.search(r"^[^\n{|!<]*'''", _lead(text), re.MULTILINE)
    at = opening.start() if opening else 0
    return text[:at] + image + text[at:]


async def add_missing_lead_image(
    source_text: str,
    target_client: MediaWikiClient,
    source_client: MediaWikiClient,
) -> tuple[str, str | None]:
    """Returns (source text, added file name or None)."""
    header = _header_templates(source_text)
    body = _lead(source_text)
    for tmpl in header:
        body = body.replace(str(tmpl), "", 1)
    if _HAS_IMAGE_RE.search(_HIDDEN_RE.sub("", body)):
        return source_text, None
    templates = {}
    for tmpl in header:
        name = str(tmpl.name).strip()
        if name and not set(name) & set("#:{<"):
            templates.setdefault(name, tmpl)
    if not templates:
        return source_text, None
    existing = await target_client.existing_templates(list(templates))
    # An image in a template the target does have is not lost.
    if any(existing.get(name) and _image_in(str(tmpl)) for name, tmpl in templates.items()):
        return source_text, None

    for name, tmpl in templates.items():
        if existing.get(name):
            continue
        found = _image_in(str(tmpl))
        if not found:
            try:
                page = await source_client.fetch_article(f"Template:{name}", follow_redirects=True)
            except MediaWikiError:
                continue
            found = _image_in(page.wikitext)
        # Non-free files are local to the source wiki and would not show.
        if found and (await target_client.existing_files([found[0]]))[found[0]]:
            return _insert(source_text, *found), found[0]
    return source_text, None
