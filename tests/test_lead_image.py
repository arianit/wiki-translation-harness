import asyncio
from types import SimpleNamespace

from wiki_translation_harness.lead_image import add_missing_lead_image

SOURCE = "{{Use dmy dates}}\n{{General geometry}}\n\n'''Geometry''' is a branch.\n\n== History ==\n"
TEMPLATE = (
    "{{#invoke:sidebar|collapsible\n| image = [[File:Sphere.svg|frameless|alt=A sphere]]\n"
    "| caption = [[Projective geometry|Projecting]] a [[sphere]]\n}}"
)


class Target:
    def __init__(self, templates=(), files=("Sphere.svg",)):
        self.templates, self.files = templates, files

    async def existing_templates(self, names):
        return {n: n if n in self.templates else None for n in names}

    async def existing_files(self, names):
        return {n: n in self.files for n in names}


class Source:
    async def fetch_article(self, title, follow_redirects=False):
        return SimpleNamespace(wikitext=TEMPLATE if title == "Template:General geometry" else "x")


def run(source=SOURCE, target=None):
    return asyncio.run(add_missing_lead_image(source, target or Target(), Source()))


def test_image_and_caption_of_missing_sidebar_are_added_above_opening_sentence():
    text, name = run()
    assert name == "Sphere.svg"
    assert (
        "\n[[File:Sphere.svg|thumb|[[Projective geometry|Projecting]] a [[sphere]]]]\n'''Geometry'''"
    ) in text
    assert run(text) == (text, None)


def test_image_parameter_in_the_article_is_used():
    source = "{{Infobox gone|image = Photo.jpg|caption = A photo}}\n'''X''' is.\n"
    text, name = run(source, Target(files=("Photo.jpg",)))
    assert name == "Photo.jpg"
    assert "[[File:Photo.jpg|thumb|A photo]]" in text


def test_nothing_added_when_template_exists_or_file_cannot_show():
    source = "{{Infobox kept|image = Photo.jpg}}\n{{General geometry}}\n'''X''' is.\n"
    assert run(source, Target(templates=("Infobox kept",))) == (source, None)
    assert run(target=Target(templates=("General geometry", "Use dmy dates"))) == (SOURCE, None)
    assert run(target=Target(files=())) == (SOURCE, None)
