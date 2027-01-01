"""run_assembly_repair is pipeline.py's whole-article validate/repair loop
— the counterpart to translator.translate_chunk's per-chunk loop, but
operating on the assembled article and with its own round budget
(max_assembly_repair_rounds). Tested directly rather than through the full
run_pipeline(), which would require mocking fetch/plan/cache/OpenRouter
pricing lookups unrelated to this loop's own logic.

Static (validator.py) defects are used to drive most of these tests rather
than live-API ones, since the static checks need no network and are
already covered by test_validator.py — this file's job is proving the
orchestration (round counting, chunk-targeted repair, the cap, and
independence from the per-chunk loop), not re-testing either validator.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from wiki_translation_harness.cache import TranslationCache, compute_key
from wiki_translation_harness import claude_code_client
from wiki_translation_harness.models import Chunk, ChunkStatus, Config, RunStats, ValidationIssue
from wiki_translation_harness.pipeline import (
    _ArticleRunner,
    run_assembly_repair,
    run_review_pass,
    _consistency_directives,
)
from wiki_translation_harness.reference_fixes import (
    collapse_duplicate_list_defined_refs,
    drop_stray_reference_lists,
    extend_references_block_over_trailing_defs,
    merge_split_references_blocks,
    restore_orphaned_ref_definitions,
    drop_unsupported_ref_reuses,
    collapse_conflicting_ref_definitions,
    restore_ref_group_names,
    restore_ref_names,
)
from wiki_translation_harness.skill_loader import SkillContent
from wiki_translation_harness.verification import VerifiedFacts


@pytest.mark.asyncio
@pytest.mark.parametrize("quota_wait", [False, True])
async def test_article_timeout_excludes_shared_claude_quota_wait(monkeypatch, quota_wait):
    monkeypatch.setattr(claude_code_client, "_limit_wait_until", 0.0)
    chunk = SimpleNamespace(status=ChunkStatus.PENDING)

    async def translate_chunk(source, chunks, chunk, facts, stats):
        if quota_wait:
            await claude_code_client._wait_for_limit_reset(0.15, "test quota")
        else:
            await asyncio.sleep(0.15)
        chunk.status = ChunkStatus.TRANSLATED
        stats["chunks_done"] += 1

    runner = SimpleNamespace(
        config=SimpleNamespace(glossary=False, article_timeout_s=0.05),
        engines=None,
        stats=RunStats(),
        _translate_chunk=translate_chunk,
        _article_done=lambda *_: None,
    )
    result = await _ArticleRunner._translate_chunks(runner, SimpleNamespace(title="Test"), [chunk], None)
    assert result is quota_wait
    assert chunk.status == (ChunkStatus.TRANSLATED if quota_wait else ChunkStatus.FAILED)


class FakeOpenRouterClient:
    """Matches test_translator.py's fake — repair_chunk (via run_completion)
    calls client.chat_completion(model, messages, temperature, on_retry=...)."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    async def chat_completion(self, model, messages, temperature=0.0, on_retry=None, usage_out=None):
        self.calls.append(messages)
        text = self.responses.pop(0)
        return text, 100, 50


class FakeMediaWikiClient:
    """Only parse_wikitext is exercised by run_assembly_repair (via
    live_validator.validate_wikitext_live)."""

    def __init__(self, responses: list[dict] | None = None, raise_if_called: bool = False):
        self.responses = list(responses or [])
        self.raise_if_called = raise_if_called
        self.calls = 0

    async def parse_wikitext(self, text: str, title: str = "API") -> dict:
        self.calls += 1
        if self.raise_if_called:
            raise AssertionError("parse_wikitext should not have been called")
        if self.responses:
            return self.responses.pop(0)
        return {"text": "<p>clean</p>", "templates": []}


def _skill() -> SkillContent:
    return SkillContent(skill_md="Translate faithfully.", reference_texts={})


def _config(**overrides) -> Config:
    base = dict(
        model="test-model",
        source_lang="en",
        target_lang="sq",
        live_validate=False,
        max_assembly_repair_rounds=3,
    )
    base.update(overrides)
    return Config.model_validate(base)


def _chunk(text: str, order: int = 0) -> Chunk:
    return Chunk(
        article_title="Test Article",
        section_titles=[f"S{order}"],
        order=order,
        text=text,
        token_estimate=10,
        translated_text=text,
    )


class _FakeSource:
    title = "Test Article"
    wikitext = "English source text."
    source_lang = "en"


@pytest.mark.asyncio
async def test_no_issues_needs_no_repair():
    chunk = _chunk("Prozë krejt e pastër shqipe.")
    client = FakeOpenRouterClient([])  # would raise IndexError if a repair call happened
    stats = RunStats()

    assembled, issues, rounds, _, _ = await run_assembly_repair(
        [chunk], _FakeSource(), _config(), client, _skill(), None,
        FakeMediaWikiClient(raise_if_called=True), None, stats,
    )

    assert issues == []
    assert rounds == 0
    assert client.calls == []


@pytest.mark.asyncio
async def test_resolves_within_cap():
    # {{harvc}} is a static defect (validator.py) — no network needed to detect it.
    chunk = _chunk("Bibliografia.\n{{harvc|last=Smith|c=Ch1}}\n")
    client = FakeOpenRouterClient(["Bibliografia.\n{{Cite book|last=Smith}}\n"])
    stats = RunStats()

    assembled, issues, rounds, _, _ = await run_assembly_repair(
        [chunk], _FakeSource(), _config(max_assembly_repair_rounds=3), client, _skill(), None,
        FakeMediaWikiClient(raise_if_called=True), None, stats,
    )

    assert issues == []
    assert rounds == 1
    assert "harvc" not in assembled
    assert chunk.translated_text.strip() == "Bibliografia.\n{{Cite book|last=Smith}}"
    assert stats.repair_attempts == 1
    assert stats.model_usage["test-model"].calls == 1  # config.model, per _config()'s default


@pytest.mark.asyncio
async def test_exhausts_cap_returns_remaining_issues():
    chunk = _chunk("{{harvc|last=Smith}}")
    # Every repair attempt still contains {{harvc}} — never actually fixed.
    client = FakeOpenRouterClient(["{{harvc|last=Smith}} v2", "{{harvc|last=Smith}} v3"])
    stats = RunStats()

    assembled, issues, rounds, _, _ = await run_assembly_repair(
        [chunk], _FakeSource(), _config(max_assembly_repair_rounds=2), client, _skill(), None,
        FakeMediaWikiClient(raise_if_called=True), None, stats,
    )

    assert rounds == 2
    assert any(i.kind == "harvc_used" for i in issues)
    assert len(client.calls) == 2
    assert stats.repair_attempts == 2


@pytest.mark.asyncio
async def test_only_the_affected_chunk_gets_repaired():
    broken = _chunk("{{harvc|last=Smith}}", order=0)
    clean = _chunk("Prozë krejt e pastër.", order=1)
    client = FakeOpenRouterClient(["{{Cite book|last=Smith}}"])
    stats = RunStats()

    await run_assembly_repair(
        [broken, clean], _FakeSource(), _config(max_assembly_repair_rounds=3), client, _skill(), None,
        FakeMediaWikiClient(raise_if_called=True), None, stats,
    )

    assert len(client.calls) == 1  # only the broken chunk's repair call
    assert clean.translated_text == "Prozë krejt e pastër."  # untouched


@pytest.mark.asyncio
async def test_live_validate_enabled_issue_repairs_via_live_check():
    chunk = _chunk("{{NonExistentTemplateXYZ}} {{Reflist}}")
    # First parse: reports the template as missing (drives one repair round).
    # Second parse (post-repair): clean.
    mw_client = FakeMediaWikiClient(
        responses=[
            {"text": "<p>irrelevant</p>", "templates": [{"ns": 10, "title": "Stampa:NonExistentTemplateXYZ", "exists": False}]},
            {"text": "<p>clean</p>", "templates": [{"ns": 10, "title": "Stampa:Sfn", "exists": True}]},
        ]
    )
    client = FakeOpenRouterClient(["Fixed: {{Sfn|Smith|2020}} {{Reflist}}"])
    stats = RunStats()

    assembled, issues, rounds, _, _ = await run_assembly_repair(
        [chunk], _FakeSource(), _config(live_validate=True, max_assembly_repair_rounds=2),
        client, _skill(), None, mw_client, None, stats,
    )

    assert issues == []
    assert rounds == 1
    assert mw_client.calls == 2


@pytest.mark.asyncio
async def test_unlocalized_issue_reaches_every_chunk():
    # An orphaned-named-ref finding's line_number/snippet come back None
    # (see test_live_validator.py) — it can't be pinned to one chunk, so
    # every chunk should see it in its repair error list rather than the
    # issue being silently dropped from every chunk's prompt.
    a = _chunk("Chunk A text.", order=0)
    b = _chunk("Chunk B text.", order=1)
    orphaned_ref_html = (
        '<span class="error mw-ext-cite-error">Gabim citimi: Etiketë ref e pavlefshme</span>'
    )
    mw_client = FakeMediaWikiClient(
        responses=[
            {"text": orphaned_ref_html, "templates": []},
            {"text": "<p>clean</p>", "templates": []},
        ]
    )
    client = FakeOpenRouterClient(["Chunk A fixed.", "Chunk B fixed."])
    stats = RunStats()

    await run_assembly_repair(
        [a, b], _FakeSource(), _config(live_validate=True, max_assembly_repair_rounds=2),
        client, _skill(), None, mw_client, None, stats,
    )

    assert len(client.calls) == 2  # both chunks got a repair call
    for call in client.calls:
        user_message = call[-1]["content"]
        assert "Gabim citimi" in user_message


@pytest.mark.asyncio
async def test_unlocalized_ref_issue_only_reaches_chunk_mentioning_that_ref():
    # An orphaned named ref can't be pinned to a chunk by line number, but its
    # message names `<ref name="RefA"/>` — the finding should reach ONLY the
    # chunk whose text mentions that ref, not every chunk.
    clean = _chunk("Prozë krejt e pastër.", order=0)
    with_ref = _chunk("Vijazimi.\nKjo qe e dhëna.<ref name=\"RefA\"/>\n{{Reflist}}\n", order=1)
    orphaned_ref_html = (
        '<span class="error mw-ext-cite-error">Gabim citimi: Etiketë &lt;ref&gt; e '
        'pavlefshme;\nasnjë tekst nuk u dha për refs e quajtura "RefA"</span>'
    )
    mw_client = FakeMediaWikiClient(
        responses=[
            {"text": orphaned_ref_html, "templates": []},
            {"text": "<p>clean</p>", "templates": []},
        ]
    )
    client = FakeOpenRouterClient(["Chunk with ref fixed."])
    stats = RunStats()

    assembled, issues, rounds, _, _ = await run_assembly_repair(
        [clean, with_ref], _FakeSource(), _config(live_validate=True, max_assembly_repair_rounds=2),
        client, _skill(), None, mw_client, None, stats,
    )

    assert issues == []
    assert rounds == 1
    assert len(client.calls) == 1  # only the ref-holding chunk got a repair call
    assert with_ref.translated_text == "Chunk with ref fixed."
    assert clean.translated_text == "Prozë krejt e pastër."  # untouched


@pytest.mark.asyncio
async def test_repaired_chunk_is_re_cached(tmp_path: Path):
    # translate_chunk's own cache.set (translator.py) runs pre-repair, when
    # a chunk is first translated. Without re-caching here, a fix made by
    # this assembly-level loop is invisible to future reruns' cache lookups
    # — this proves the fix actually reaches the cache under the same key
    # translate_chunk/translator.py would look it up with.
    chunk = _chunk("{{harvc|last=Smith}}")
    client = FakeOpenRouterClient(["{{Cite book|last=Smith}}"])
    stats = RunStats()
    cache = TranslationCache(tmp_path / "cache.sqlite3")
    config = _config(max_assembly_repair_rounds=3)
    skill = _skill()

    try:
        await run_assembly_repair(
            [chunk], _FakeSource(), config, client, skill, None,
            FakeMediaWikiClient(raise_if_called=True), None, stats,
            cache=cache, facts=None,
        )

        key = compute_key(config.model, chunk.source_lang, config.target_lang, chunk.text, skill.content_hash, "")
        assert cache.get(key) == chunk.translated_text
        assert "harvc" not in cache.get(key)
    finally:
        cache.close()


@pytest.mark.asyncio
async def test_repaired_chunk_is_re_cached_under_translation_key(tmp_path: Path):
    # The verified-facts block in the key grows while the article is
    # translated (established ill renderings), so the repair must reuse the
    # key translate_chunk actually read rather than recompute it.
    chunk = _chunk("{{harvc|last=Smith}}")
    chunk.cache_key = "key-translate-chunk-used"
    client = FakeOpenRouterClient(["{{Cite book|last=Smith}}"])
    cache = TranslationCache(tmp_path / "cache.sqlite3")
    try:
        await run_assembly_repair(
            [chunk], _FakeSource(), _config(max_assembly_repair_rounds=3), client, _skill(), None,
            FakeMediaWikiClient(raise_if_called=True), None, RunStats(),
            cache=cache, facts=VerifiedFacts(),
        )
        assert cache.get("key-translate-chunk-used") == chunk.translated_text
        assert "harvc" not in chunk.translated_text
    finally:
        cache.close()


# run_review_pass: the semantic-fidelity review pass (review.py), run once
# run_assembly_repair above has already passed clean. The same
# FakeOpenRouterClient drives both the review call (JSON findings) and any
# resulting repair_chunk() call, in call order, since review_client serves
# both roles here exactly as it does in the real pipeline (config.
# resolve_review_model/resolve_review_provider commonly resolve review to
# the same client as complex_model).


@pytest.mark.asyncio
async def test_review_pass_finds_and_fixes_issue():
    chunk = _chunk("Parisi eshte nje qytet i madh.")
    client = FakeOpenRouterClient(
        [
            '[{"kind": "grammar_case", "message": "Wrong case.", "snippet": "Parisi eshte"}]',
            "Parisi është një qytet i madh.",  # repair_chunk's fix
            "[]",  # re-check after repair: clean
        ]
    )
    stats = RunStats()

    assembled, issues, rounds, _ = await run_review_pass(
        [chunk], _FakeSource(), _config(review_max_repair_attempts=2), "Parisi eshte nje qytet i madh.",
        client, "review-model", _skill(), None, FakeMediaWikiClient(raise_if_called=True), stats, VerifiedFacts(),
    )

    assert issues == []
    assert rounds == 1
    assert assembled == "Parisi është një qytet i madh."
    assert chunk.translated_text == "Parisi është një qytet i madh."
    assert stats.review_attempts == 1
    assert stats.review_corrections_applied == 1
    assert stats.review_findings_total == 1
    # 3 chat_completion calls total (2 review calls + 1 repair), all on
    # "review-model" -- confirms review.py's calls and the review-driven
    # repair both get attributed to the same per-model breakdown entry.
    assert stats.model_usage["review-model"].calls == 3
    assert stats.model_usage["review-model"].tokens_in == 300


@pytest.mark.asyncio
async def test_review_pass_repair_sees_source_and_may_reword():
    # Regression: review findings used to go through the syntax-only repair
    # prompt, which told the model to keep all wording, so wording findings
    # survived every round.
    chunk = _chunk("Obelisku i Tutmosit III.")
    chunk.text = "The Obelisk of Theodosius."
    client = FakeOpenRouterClient(
        [
            '[{"kind": "semantic_fidelity", "message": "Wrong obelisk.", "snippet": "Obelisku i Tutmosit III"}]',
            "Obelisku i Teodosit.",
            "[]",
        ]
    )

    assembled, issues, rounds, _ = await run_review_pass(
        [chunk], _FakeSource(), _config(review_max_repair_attempts=2), "Obelisku i Tutmosit III.",
        client, "review-model", _skill(), None, FakeMediaWikiClient(raise_if_called=True), RunStats(), VerifiedFacts(),
    )

    assert issues == []
    assert assembled == "Obelisku i Teodosit."
    repair_messages = client.calls[1]
    assert "keep all wording" not in repair_messages[0]["content"]
    assert "The Obelisk of Theodosius." in repair_messages[1]["content"]
    assert "Wrong obelisk." in repair_messages[1]["content"]


@pytest.mark.asyncio
async def test_review_pass_structural_only_chunk_keeps_syntax_prompt():
    chunk = _chunk("Parisi [[eshte nje qytet.")
    client = FakeOpenRouterClient(["[]", "Parisi [[është]] një qytet.", "[]"])

    assembled, issues, rounds, _ = await run_review_pass(
        [chunk], _FakeSource(), _config(review_max_repair_attempts=2), "Parisi [[eshte nje qytet.",
        client, "review-model", _skill(), None, FakeMediaWikiClient(raise_if_called=True), RunStats(), VerifiedFacts(),
    )

    assert rounds == 1
    assert "keep all wording" in client.calls[1][0]["content"]
    assert f"BEGIN SOURCE WIKITEXT ---\n{chunk.text}" in client.calls[1][1]["content"]


@pytest.mark.asyncio
async def test_review_pass_reapplies_post_processing_after_repair():
    # Regression: the review pass used to reassemble with plain
    # assemble_chunks(), so a review repair silently undid every
    # post-processing fix in the saved article.
    chunk = _chunk("Parisi eshte nje qytet.{{sfn|Smith|2020|f=5}} {{Reflist}}")
    chunk.text = "Paris is a city.{{sfn|Smith|2020|p=5}} {{Reflist}}"
    client = FakeOpenRouterClient(
        [
            '[{"kind": "grammar_case", "message": "Wrong case.", "snippet": "Parisi eshte"}]',
            # The repair keeps the mistranslated |f= and adds a note of its own.
            "Parisi është një qytet.{{sfn|Smith|2020|f=5}} {{Reflist}}<!-- rregullova rasën -->",
            "[]",
        ]
    )

    assembled, issues, _, removed_comments = await run_review_pass(
        [chunk], _FakeSource(), _config(review_max_repair_attempts=2), "Parisi eshte nje qytet.{{sfn|Smith|2020|p=5}} {{Reflist}}",
        client, "review-model", _skill(), None, FakeMediaWikiClient(raise_if_called=True), RunStats(), VerifiedFacts(),
    )

    assert issues == []
    assert assembled == "Parisi është një qytet.{{sfn|Smith|2020|p=5}} {{Reflist}}"
    assert removed_comments == ["rregullova rasën"]


@pytest.mark.asyncio
async def test_review_pass_localizes_finding_to_owning_chunk_only():
    a = _chunk("Chunk A has a problem here.", order=0)
    b = _chunk("Chunk B is perfectly fine.", order=1)
    client = FakeOpenRouterClient(
        [
            '[{"kind": "semantic_fidelity", "message": "Bad.", "snippet": "Chunk A has a problem here."}]',
            "Chunk A fixed.",
            "[]",
        ]
    )
    stats = RunStats()
    initial = f"{a.translated_text}\n{b.translated_text}"

    await run_review_pass(
        [a, b], _FakeSource(), _config(), initial, client, "review-model", _skill(), None,
        FakeMediaWikiClient(raise_if_called=True), stats, VerifiedFacts(),
    )

    assert a.translated_text == "Chunk A fixed."
    assert b.translated_text == "Chunk B is perfectly fine."  # untouched


@pytest.mark.asyncio
async def test_review_pass_structural_safety_net_catches_review_driven_regression():
    # The review call itself reports no findings, but the assembled text
    # already has a static defect ({{harvc}}) -- the structural safety-net
    # check (re-running _validate_assembled each round) must still catch
    # and repair it, independent of what the review model said.
    chunk = _chunk("{{harvc|last=Smith}}")
    client = FakeOpenRouterClient(["[]", "{{Cite book|last=Smith}}", "[]"])
    stats = RunStats()

    assembled, issues, rounds, _ = await run_review_pass(
        [chunk], _FakeSource(), _config(review_max_repair_attempts=2), "{{harvc|last=Smith}}",
        client, "review-model", _skill(), None, FakeMediaWikiClient(raise_if_called=True), stats, VerifiedFacts(),
    )

    assert issues == []
    assert rounds == 1
    assert "harvc" not in assembled


@pytest.mark.asyncio
async def test_review_pass_restores_last_clean_text_when_repair_leaves_a_structural_error():
    # Regression (Religion): a review-driven rewrite left one more "}}" than
    # "{{" and the article was saved with a flag.
    chunk = _chunk("Parisi eshte {{lang|fr|Paris}} i madh.")
    client = FakeOpenRouterClient(
        [
            '[{"kind": "grammar_case", "message": "Wrong case.", "snippet": "Parisi eshte"}]',
            "Parisi është {{lang|fr|Paris i madh.",  # repair breaks the template
            "[]",
            "Parisi është {{lang|fr|Paris i madh!",  # structural repair fails too
            "[]",
        ]
    )

    assembled, issues, rounds, _ = await run_review_pass(
        [chunk], _FakeSource(), _config(review_max_repair_attempts=2), "Parisi eshte {{lang|fr|Paris}} i madh.",
        client, "review-model", _skill(), None, FakeMediaWikiClient(raise_if_called=True), RunStats(), VerifiedFacts(),
    )

    assert assembled == "Parisi eshte {{lang|fr|Paris}} i madh."
    assert chunk.translated_text == "Parisi eshte {{lang|fr|Paris}} i madh."
    assert [i.kind for i in issues] == ["grammar_case"]  # the unresolved review finding, not the break


def test_consistency_directives_pick_the_most_used_form_for_every_chunk():
    # Regression (Religion, Fundamentalism): the finding reached one chunk,
    # whose model could not see the other spelling.
    chunks = [
        _chunk("Flavio Josefi shkroi. Flavio Josefi tha."),
        _chunk("Flavius Jozefi u kthye."),
        _chunk("Asgjë këtu."),
    ]
    for c in chunks:
        c.translated_text = c.text
    issue = ValidationIssue(
        kind="entity_consistency",
        message="Josephus is rendered as “Flavius Jozefi” here and “Flavio Josefi” later.",
        severity="warning",
    )
    directives = _consistency_directives([issue], chunks)
    assert list(directives) == [id(chunks[1])]
    assert "use “Flavio Josefi”" in directives[id(chunks[1])][0]
    assert "“Flavius Jozefi”" in directives[id(chunks[1])][0]


def test_consistency_directives_ignore_other_kinds_and_forms_not_in_the_text():
    chunks = [_chunk("Vetëm njëra formë: Jinnah.")]
    chunks[0].translated_text = chunks[0].text
    unrelated = ValidationIssue(kind="grammar_case", message="“Jinnah” and “Xhinah”", severity="warning")
    one_form = ValidationIssue(kind="entity_consistency", message="“Jinnah” vs “Xhinah”", severity="warning")
    assert _consistency_directives([unrelated, one_form], chunks) == {}


@pytest.mark.asyncio
async def test_review_pass_uses_review_model_not_config_model():
    chunk = _chunk("Prozë.")
    client = FakeOpenRouterClient(["[]"])
    stats = RunStats()

    calls_with_model = []
    original_chat_completion = client.chat_completion

    async def _tracking_chat_completion(model, *args, **kwargs):
        calls_with_model.append(model)
        return await original_chat_completion(model, *args, **kwargs)

    client.chat_completion = _tracking_chat_completion

    await run_review_pass(
        [chunk], _FakeSource(), _config(model="draft-model"), "Prozë.", client, "review-model-xyz",
        _skill(), None, FakeMediaWikiClient(raise_if_called=True), stats, VerifiedFacts(),
    )

    assert calls_with_model == ["review-model-xyz"]


def test_merge_split_references_blocks_drops_spurious_first_closer():
    text = (
        "=== Citime ===\n<references>\n<ref name=\"A\">a</ref>\n</references>\n"
        "<ref name=\"B\">b</ref>\n</references>\n=== Bibliografia ===\n"
    )
    patched, merged = merge_split_references_blocks(text)
    assert merged == 1
    assert patched == (
        "=== Citime ===\n<references>\n<ref name=\"A\">a</ref>\n"
        "<ref name=\"B\">b</ref>\n</references>\n=== Bibliografia ===\n"
    )


def test_merge_split_references_blocks_leaves_well_formed_blocks_alone():
    text = (
        "== Shënime ==\n<references group=\"sh\">\n<ref name=\"A\">a</ref>\n</references>\n"
        "=== Citime ===\n<references>\n<ref name=\"B\">b</ref>\n</references>\n"
        "{{Reflist}}\n<references />\n"
    )
    assert merge_split_references_blocks(text) == (text, 0)


def test_merge_split_references_blocks_does_not_cross_headings():
    # A stray closer in a later section is not the other half of the earlier block.
    text = "<references>\n</references>\n== Next ==\n</references>\n"
    assert merge_split_references_blocks(text) == (text, 0)


def test_restore_ref_group_names_maps_translated_group_back_to_source():
    # Regression (Albert Einstein): group=note became group="shënim" in some
    # chunks but not in {{Reflist|group=note|refs=...}}.
    source = 'x<ref group=note name=A/>\n{{reflist|group=note|refs=\n<ref name=A>a</ref>\n}}\n'
    text = 'x<ref group="shënim" name=A/>\n{{Reflist|group=note|refs=\n<ref name=A>a</ref>\n}}\n'
    patched, renamed = restore_ref_group_names(text, source)
    assert renamed == {"shënim": "note"}
    assert patched == source.replace("group=note name", 'group="note" name').replace("reflist", "Reflist")


def test_restore_ref_group_names_leaves_ambiguous_groups_alone():
    source = '<ref group="a">x</ref><ref group="b">y</ref>'
    text = '<ref group="ä">x</ref><ref group="bë">y</ref>'
    assert restore_ref_group_names(text, source) == (text, {})


def test_restore_ref_group_names_maps_invented_group_to_the_implicit_efn_group():
    # Regression (Mount Everest, Periodic table): the source names no group;
    # {{efn}} puts its notes in lower-alpha and sqwiki's {{Listë shënimesh}}
    # lists only that group. The model rewrote the efn as <ref group="sh">.
    source = "x{{efn|Note.}}\n==Notes==\n{{notelist}}\n"
    text = 'x<ref group="sh">Shënim.</ref>\n<ref group="note" name="b" />\n== Shënime ==\n{{Listë shënimesh}}\n'
    patched, renamed = restore_ref_group_names(text, source)
    assert renamed == {"sh": "lower-alpha", "note": "lower-alpha"}
    assert 'group="sh"' not in patched and 'group="note"' not in patched
    assert patched.count('group="lower-alpha"') == 2


def test_restore_ref_group_names_ignores_implicit_group_when_every_note_names_one():
    source = "x{{efn|group=note|Note.}}\n{{notelist|group=note}}\n"
    text = 'x<ref group="shënim">Shënim.</ref>\n{{Listë shënimesh|group=shënim}}\n'
    patched, renamed = restore_ref_group_names(text, source)
    assert renamed == {"shënim": "note"}


def test_drop_stray_reference_lists_counts_a_notelist_as_a_lower_alpha_reflist():
    # Regression (Los Angeles, Julius Caesar): every list the model wrote
    # was removed because the source's {{nlist}} counted as no list at all.
    source = "x{{efn|Note.}}\n==Notes==\n{{notelist}}\n==References==\n{{reflist}}\n"
    text = (
        'x{{Efn|Shënim.}}\n<references group="lower-alpha" />\n== Shënime ==\n'
        "{{Reflist|group=lower-alpha}}\n== Referime ==\n{{Reflist}}\n"
    )
    patched, removed = drop_stray_reference_lists(text, source)
    assert removed == 1
    assert patched == (
        "x{{Efn|Shënim.}}\n== Shënime ==\n{{Reflist|group=lower-alpha}}\n== Referime ==\n{{Reflist}}\n"
    )


def test_drop_stray_reference_lists_keeps_the_list_under_the_notes_heading():
    source = "x{{efn|Note.}}\n==Notes==\n{{notelist}}\n==References==\n{{reflist}}\n"
    text = (
        'x{{Efn|Shënim.}}\n== Shënime ==\n{{Reflist|group=lower-alpha}}\n== Referime ==\n{{Reflist}}\n'
        '{{Authority control}}\n<references group="lower-alpha"/>\n'
    )
    patched, removed = drop_stray_reference_lists(text, source)
    assert removed == 1
    assert patched == (
        "x{{Efn|Shënim.}}\n== Shënime ==\n{{Reflist|group=lower-alpha}}\n== Referime ==\n{{Reflist}}\n"
        "{{Authority control}}\n"
    )


def test_drop_stray_reference_lists_recognises_enwiki_notelist_aliases():
    source = "x\n{{nlist}}\n"
    text = "x\n{{Listë shënimesh}}\n"
    assert drop_stray_reference_lists(text, source) == (text, 0)


def test_drop_stray_reference_lists_removes_lists_the_source_lacks():
    # Regression (Albert Einstein): the source's one <references> block
    # came back with a <references group=.../> or <references /> after
    # every chunk boundary, plus one under a random mid-article heading.
    source = (
        "== Life ==\nProse.\n== Notes ==\n{{reflist|group=note|refs=\n<ref name=N>n</ref>\n}}\n"
        "== References ==\n<references>\n<ref name=A>a</ref>\n<ref name=B>b</ref>\n</references>\n"
    )
    text = (
        '== Jeta ==\n<references group="note" />\nProzë.\n== Shënime ==\n'
        "{{Reflist|group=note|refs=\n<ref name=N>n</ref>\n}}\n"
        '== Referime ==\n<references>\n<ref name=A>a</ref>\n</references>\n<references group="note"/>\n'
        '<ref name=B>b</ref>\n<references group="note"></references>\n<references />\n'
    )
    patched, removed = drop_stray_reference_lists(text, source)
    assert removed == 4
    assert patched == (
        "== Jeta ==\nProzë.\n== Shënime ==\n{{Reflist|group=note|refs=\n<ref name=N>n</ref>\n}}\n"
        "== Referime ==\n<references>\n<ref name=A>a</ref>\n</references>\n<ref name=B>b</ref>\n"
    )


def test_drop_stray_reference_lists_keeps_lists_the_source_has():
    source = "a\n== Notes ==\n{{notelist}}\n== References ==\n{{reflist}}\n"
    text = "a\n== Shënime ==\n{{Notelist}}\n== Referime ==\n{{Reflist}}\n"
    assert drop_stray_reference_lists(text, source) == (text, 0)


def test_drop_stray_reference_lists_keeps_the_last_of_duplicates():
    source = "x\n{{reflist}}\n"
    text = "x\n{{Reflist}}\ny\n{{Reflist}}\n"
    assert drop_stray_reference_lists(text, source) == ("x\ny\n{{Reflist}}\n", 1)


def test_extend_references_block_over_trailing_defs():
    text = (
        "== Referime ==\n<references>\n<ref name=A>a</ref>\n</references>\n"
        "<!-- shënim i modelit -->\n<ref name=B>b</ref>\n\n<ref name=C>c</ref>\n=== Veprat ===\n"
    )
    patched, moved = extend_references_block_over_trailing_defs(text)
    assert moved == 2
    assert patched == (
        "== Referime ==\n<references>\n<ref name=A>a</ref>\n"
        "<!-- shënim i modelit -->\n<ref name=B>b</ref>\n\n<ref name=C>c</ref>\n</references>\n"
        "=== Veprat ===\n"
    )


def test_extend_references_block_leaves_prose_after_block_alone():
    text = "<references>\n<ref name=A>a</ref>\n</references>\nProzë.<ref name=B>b</ref>\n"
    assert extend_references_block_over_trailing_defs(text) == (text, 0)


def test_restore_ref_names_undoes_collapsed_names_from_cluj_napoca():
    # Seven different Brubaker citations ended up under one invented name.
    source = (
        'A.<ref>Brubaker et al. 2006, p.xxi</ref> B.<ref name="Brubaker et al">Brubaker et al. 2006, p.91</ref>'
        ' C.<ref>Brubaker et al. 2006, p.92</ref><ref name="Brubaker et al" />\n'
    )
    text = (
        'A.<ref name="Brubaker et-4">Brubaker et al. 2006, p.xxi</ref>'
        ' B.<ref name="Brubaker et-4">Brubaker et al. 2006, f. 91</ref>'
        ' C.<ref name="Brubaker et-4">Brubaker et al. 2006, f. 92</ref><ref name="Brubaker et-4" />\n'
    )
    patched, changes = restore_ref_names(text, source)
    assert patched == (
        'A.<ref>Brubaker et al. 2006, p.xxi</ref>'
        ' B.<ref name="Brubaker et al">Brubaker et al. 2006, f. 91</ref>'
        ' C.<ref>Brubaker et al. 2006, f. 92</ref><ref name="Brubaker et al" />\n'
    )
    assert changes == {"Brubaker et-4": [None, "Brubaker et al", None, "Brubaker et al"]}


def test_restore_ref_names_restores_a_consistent_rename_with_a_url_match():
    source = '<ref name="Nicula">András et al. 2003, p.142 http://x.ro/a</ref><ref name="Nicula"/>'
    text = "<ref name='Nicula-1'>András et al. 2003, f.142 http://x.ro/a</ref><ref name=Nicula-1 />"
    patched, changes = restore_ref_names(text, source)
    assert patched == (
        '<ref name="Nicula">András et al. 2003, f.142 http://x.ro/a</ref><ref name="Nicula" />'
    )
    assert changes == {"Nicula-1": ["Nicula", "Nicula"]}


def test_restore_ref_names_leaves_source_names_and_unmatched_refs_alone():
    source = '<ref name="A">a 2001</ref><ref>b 2002</ref><ref>c 2002</ref>'
    # "A" is a source name, "X" matches no source ref, and "Y" matches
    # unnamed source refs only, so its definition loses the name; the bodyless
    # reuse has no named target to follow and stays put.
    text = '<ref name="A">a 2001</ref><ref name="X">z 1999</ref><ref name="Y">b 2002</ref><ref name="Y" />'
    patched, changes = restore_ref_names(text, source)
    assert patched == '<ref name="A">a 2001</ref><ref name="X">z 1999</ref><ref>b 2002</ref><ref name="Y" />'
    assert changes == {"Y": [None]}


def test_restore_ref_names_ignores_refs_without_urls_or_numbers():
    source = "<ref>Anonim</ref><ref name=\"S\">Tjetër</ref>"
    text = '<ref name="Z">Anonim</ref>'
    assert restore_ref_names(text, source) == (text, {})


def test_restore_orphaned_ref_definitions_copies_dropped_definition_from_source():
    # Translation condensed away the sentence carrying the definition but
    # kept the later reuse — the Soviet Union "Hanson" case.
    source = (
        'Second economy.<ref name="Hanson">Hanson, Philip. 2003.</ref>\n'
        'Later.<ref name="Gregory" /><ref name="Hanson" />\n'
    )
    text = 'Më vonë.<ref name="Gregory">G</ref><ref name="Hanson" /> Pastaj.<ref name=Hanson/>\n'
    patched, restored = restore_orphaned_ref_definitions(text, source)
    assert restored == ["Hanson"]
    assert patched == (
        'Më vonë.<ref name="Gregory">G</ref><ref name="Hanson">Hanson, Philip. 2003.</ref>'
        " Pastaj.<ref name=Hanson/>\n"
    )


def test_restore_orphaned_ref_definitions_leaves_defined_and_unknown_refs_alone():
    source = '<ref name="A">a</ref>'
    text = '<ref name="A" /><ref name=\'A\'>a</ref><ref name="Unknown" />'
    assert restore_orphaned_ref_definitions(text, source) == (text, [])


def test_restore_orphaned_ref_definitions_not_fooled_by_unclosed_definition():
    # Regression (Albert Einstein): an unclosed definition (its </ref> lost
    # in translation) used to extend to the next definition's </ref>,
    # hiding "B" from the defined set, so a duplicate "B" was restored.
    source = '<ref name="A">a, p. 23.</ref><ref name="B">b</ref>'
    text = 'Use.<ref name="B"/>\n<references>\n<ref name="A">a, p.\n23.\n<ref name="B">b</ref>\n</references>'
    assert restore_orphaned_ref_definitions(text, source) == (text, [])


@pytest.mark.asyncio
async def test_assembly_repairs_run_concurrently_up_to_the_limit():
    in_flight = 0
    peak = 0

    class SlowClient(FakeOpenRouterClient):
        async def chat_completion(self, model, messages, temperature=0.0, on_retry=None, usage_out=None):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return "Prozë e pastër.", 100, 50

    chunks = [_chunk("{{harvc|last=Smith}}", order=i) for i in range(5)]
    await run_assembly_repair(
        chunks, _FakeSource(), _config(max_assembly_repair_rounds=1, assembly_repair_concurrency=2),
        SlowClient([]), _skill(), None, FakeMediaWikiClient(raise_if_called=True), None, RunStats(),
    )

    assert peak == 2
    assert all(c.translated_text == "Prozë e pastër." for c in chunks)

@pytest.mark.asyncio
@pytest.mark.parametrize('limited_stage', ['review', 'complex'])
async def test_secondary_limit_retries_on_primary(tmp_path, monkeypatch, limited_stage):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import wiki_translation_harness.pipeline as pipeline
    from wiki_translation_harness.engines import ClientPool
    from wiki_translation_harness.models import ArticleSource, InsufficientCreditsError, ChunkStatus
    from wiki_translation_harness.sources import ArticleInput

    cfg = _config(provider='codex', model='gpt-6-luna',
                  complex_provider='claude_code', complex_model='claude-sonnet-5-5',
                  review_provider='claude_code', review_model='claude-sonnet-5-5',
                  cache=False, verify_links=False, fill_citation_languages=False, user_agent='test-harness',
                  generate_reports=False,
                  output_dir=tmp_path / 'output', partial_output_dir=tmp_path / 'partial',
                  stats_path=tmp_path / 'stats.json')
    primary = SimpleNamespace(get_pricing_for=AsyncMock(return_value=None), aclose=AsyncMock())
    secondary = SimpleNamespace(get_pricing_for=AsyncMock(return_value=None), aclose=AsyncMock())
    monkeypatch.setattr(pipeline, 'build_client_pool', lambda config: (ClientPool({'codex': primary, 'claude_code': secondary}), config))
    monkeypatch.setattr(pipeline, 'load_skill', lambda *args: _skill())
    chunk = _chunk('Translated text')
    chunk.is_complex = limited_stage == 'complex'
    source = ArticleSource(title='Test Article', wikitext='English text')
    monkeypatch.setattr(pipeline, '_plan_article', AsyncMock(return_value=(source, [chunk], VerifiedFacts())))
    translation_calls = []

    async def translate(chunk, config, *args, **kwargs):
        translation_calls.append(config.complex_provider)
        if limited_stage == 'complex' and config.complex_provider == 'claude_code':
            raise InsufficientCreditsError('weekly limit')
        chunk.status = ChunkStatus.TRANSLATED
        return SimpleNamespace(validation=SimpleNamespace(valid=True), prompt_tokens=10, completion_tokens=10)

    monkeypatch.setattr(pipeline, 'translate_chunk', translate)
    monkeypatch.setattr(pipeline, 'run_assembly_repair', AsyncMock(return_value=('Translated text', [], 0, 0, [])))
    monkeypatch.setattr(pipeline, 'post_process_assembled', AsyncMock(return_value=('Translated text', 0)))
    review_calls = []

    async def review(chunks, source, config, assembled, client, model, *args):
        review_calls.append((client, model))
        if client is secondary:
            raise InsufficientCreditsError('weekly limit')
        return assembled, [], 0, []

    monkeypatch.setattr(pipeline, 'run_review_pass', review)
    result = await pipeline.run_pipeline(cfg, [ArticleInput(source.title)], resume_unfinished=False)
    assert result.stats.articles_completed == 1
    assert review_calls[-1] == (primary, 'gpt-6-luna')
    assert result.stats.review_provider == 'codex'
    assert result.stats.review_model == 'gpt-6-luna'
    if limited_stage == 'review':
        assert len(review_calls) == 2
    else:
        assert translation_calls == ['claude_code', 'codex']

@pytest.mark.asyncio
async def test_fallback_switch_moves_complex_tier_sharing_primary(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import wiki_translation_harness.pipeline as pipeline
    from wiki_translation_harness.engines import ClientPool
    from wiki_translation_harness.models import ArticleSource, InsufficientCreditsError, ChunkStatus
    from wiki_translation_harness.sources import ArticleInput

    cfg = _config(provider='codex', model='gpt-6-luna', complex_model='gpt-6-sol',
                  fallback_provider='claude_code', fallback_model='claude-sonnet-5-5',
                  cache=False, verify_links=False, fill_citation_languages=False, user_agent='test-harness',
                  generate_reports=False,
                  output_dir=tmp_path / 'output', partial_output_dir=tmp_path / 'partial',
                  stats_path=tmp_path / 'stats.json')
    primary = SimpleNamespace(get_pricing_for=AsyncMock(return_value=None), aclose=AsyncMock())
    fallback = SimpleNamespace(get_pricing_for=AsyncMock(return_value=None), aclose=AsyncMock())
    monkeypatch.setattr(pipeline, 'build_client_pool', lambda config: (ClientPool({'codex': primary}), config))
    monkeypatch.setattr(pipeline, 'build_llm_client', lambda config: (fallback, config.model))
    monkeypatch.setattr(pipeline, 'load_skill', lambda *args: _skill())
    chunk = _chunk('Translated text')
    chunk.is_complex = True
    source = ArticleSource(title='Test Article', wikitext='English text')
    monkeypatch.setattr(pipeline, '_plan_article', AsyncMock(return_value=(source, [chunk], VerifiedFacts())))
    complex_clients = []

    async def translate(chunk, config, client, *args, complex_client=None, **kwargs):
        complex_clients.append(complex_client)
        if complex_client is primary:
            raise InsufficientCreditsError('weekly limit')
        chunk.status = ChunkStatus.TRANSLATED
        return SimpleNamespace(validation=SimpleNamespace(valid=True), prompt_tokens=10, completion_tokens=10)

    monkeypatch.setattr(pipeline, 'translate_chunk', translate)
    monkeypatch.setattr(pipeline, 'run_assembly_repair', AsyncMock(return_value=('Translated text', [], 0, 0, [])))
    review = AsyncMock(return_value=('Translated text', [], 0, []))
    monkeypatch.setattr(pipeline, 'run_review_pass', review)
    result = await pipeline.run_pipeline(cfg, [ArticleInput(source.title)], resume_unfinished=False)
    assert result.stats.articles_completed == 1
    assert complex_clients == [primary, fallback]
    assert review.call_args.args[4] is fallback
    assert result.stats.review_provider == 'claude_code'

@pytest.mark.asyncio
async def test_unbalanced_link_only_repairs_owning_chunk():
    a = _chunk('Clean [[link]].', order=0)
    b = _chunk('Broken link]].', order=1)
    client = FakeOpenRouterClient(['Fixed [[link]].'])
    assembled, issues, _, _, _ = await run_assembly_repair(
        [a, b], _FakeSource(), _config(), client, _skill(), None,
        FakeMediaWikiClient(raise_if_called=True), None, RunStats(),
    )
    assert not issues
    assert len(client.calls) == 1
    assert a.translated_text == 'Clean [[link]].'


@pytest.mark.asyncio
async def test_rendered_harvc_error_does_not_broadcast_to_clean_chunks():
    a = _chunk('Clean prose.', order=0)
    b = _chunk('{{Harvc|last=Smith|year=2020}}', order=1)
    client = FakeOpenRouterClient(['{{Cite book|last=Smith|year=2020|title=Book}}'])
    mw = FakeMediaWikiClient([
        {'text': '<strong class="error">Script error: No such module &quot;Harvc&quot;.</strong>',
         'templates': [{'ns': 828, 'title': 'Moduli:Harvc', 'exists': False}]},
        {'text': '<p>Clean</p>', 'templates': []},
    ])
    _, issues, _, _, _ = await run_assembly_repair(
        [a, b], _FakeSource(), _config(live_validate=True), client, _skill(), None,
        mw, None, RunStats(),
    )
    assert not issues
    assert len(client.calls) == 1
    assert a.translated_text == 'Clean prose.'


@pytest.mark.asyncio
async def test_missing_unlocated_module_retains_error_without_model_calls():
    mw = FakeMediaWikiClient([{'text': '<p>Clean</p>', 'templates': [
        {'ns': 828, 'title': 'Moduli:Cite', 'exists': False},
    ]}])
    client = FakeOpenRouterClient([])
    _, issues, _, _, _ = await run_assembly_repair(
        [_chunk('Clean prose.')], _FakeSource(), _config(live_validate=True),
        client, _skill(), None, mw, None, RunStats(),
    )
    assert issues
    assert not client.calls


def test_collapse_duplicate_list_defined_refs_keeps_the_blocks_copy():
    source = (
        'Text.<ref name="a" /> More.<ref name="b" /> Own.<ref name="c">Body only.</ref>\n'
        '<references>\n<ref name="a">Source A</ref>\n<ref name="b">Source B</ref>\n</references>\n'
    )
    text = (
        'Tekst.<ref name="a">Rewritten A</ref> Më.<ref name="b" /> Vet.<ref name="c">Body only.</ref>'
        ' Grup.<ref name="a" group="note">Noted</ref>\n'
        '<references>\n<ref name="a">Source A</ref>\n<ref name="b">Source B</ref>\n</references>\n'
    )
    patched, collapsed = collapse_duplicate_list_defined_refs(text, source)
    assert collapsed == ["a"]
    assert patched.startswith('Tekst.<ref name="a" /> Më.<ref name="b" /> Vet.<ref name="c">Body only.</ref>')
    assert '<ref name="a" group="note">Noted</ref>' in patched
    assert patched.count('<ref name="a">Source A</ref>') == 1
    assert collapse_duplicate_list_defined_refs(patched, source) == (patched, [])


@pytest.mark.asyncio
async def test_repair_chunk_discards_a_repair_that_drops_the_notelist():
    from wiki_translation_harness.repair import repair_chunk

    chunk = "== Shënime ==\n{{Listë shënimesh|notes=\n{{Efn|name=x|Shënim}}\n}}\n"
    client = FakeOpenRouterClient(['== Shënime ==\n<ref group="caption">Shënim</ref>\n'])
    result = await repair_chunk(
        client, _skill(), "test-model", 0.0, "en", "sq", "Mars", "Notes", chunk, ["error: whatever"], None
    )
    assert result.text == chunk


def test_drop_unsupported_ref_reuses_removes_invented_names_only():
    # Regression (Sun): reuses of names the source never had and nothing defines.
    source = '<ref name="A">a</ref> {{efn|name=heavy|x}}'
    text = 'x<ref name="A" /><ref name="invented" />y<ref name=invented/><ref name="heavy" />'
    patched, dropped = drop_unsupported_ref_reuses(text, source)
    assert dropped == ["invented"]
    assert patched == 'x<ref name="A" />y<ref name="heavy" />'


def test_collapse_conflicting_ref_definitions_keeps_the_first():
    # Regression (Sun): one source definition repeated, translated two ways.
    source = '<ref name="short">All numbers are short scale.</ref> b <ref name="short">All numbers are short scale.</ref>'
    text = '<ref name="short">Numrat janë shkalla e shkurtër.</ref> b <ref name="short">Numrat janë [[shkalla]].</ref>'
    patched, collapsed = collapse_conflicting_ref_definitions(text, source)
    assert collapsed == ["short"]
    assert patched == '<ref name="short">Numrat janë shkalla e shkurtër.</ref> b <ref name="short" />'


def test_collapse_conflicting_ref_definitions_keeps_the_group():
    source = '<ref group=note name=s>One.</ref> <ref group=note name=s>One.</ref>'
    text = '<ref group="note" name="s">Një.</ref> <ref group="note" name="s">Njëri.</ref>'
    assert collapse_conflicting_ref_definitions(text, source)[0] == (
        '<ref group="note" name="s">Një.</ref> <ref group="note" name="s" />'
    )


def test_collapse_conflicting_ref_definitions_leaves_genuinely_different_sources_alone():
    source = '<ref name="x">one</ref> <ref name="x">two</ref>'
    text = '<ref name="x">një</ref> <ref name="x">dy</ref>'
    assert collapse_conflicting_ref_definitions(text, source) == (text, [])


def test_restore_ref_group_names_strips_groups_when_source_has_none():
    # Regression (Slavery): the source has no footnote group, yet the model
    # tagged ordinary citations <ref group="sh"> with no matching list.
    source = "x<ref>{{cite web|url=u}}</ref>\n{{Reflist}}\n"
    text = 'x<ref group="sh">{{cite web|url=u}}</ref> y<ref name="a" group="sh" />\n{{Reflist}}\n'
    patched, renamed = restore_ref_group_names(text, source)
    assert 'group=' not in patched
    assert patched.startswith('x<ref>{{cite web|url=u}}</ref> y<ref name="a" />')
    assert renamed == {"sh": ""}


def test_normalize_double_quotes_uses_straight_quotes():
    from wiki_translation_harness.pipeline import normalize_double_quotes

    text = "«Djalli ideal», „Djalli ideal“, “Djalli ideal” dhe l’Aquila"
    assert normalize_double_quotes(text) == '"Djalli ideal", "Djalli ideal", "Djalli ideal" dhe l’Aquila'


def test_assembly_line_map_accounts_for_removed_and_inserted_lines():
    from wiki_translation_harness.pipeline import _assembly_line_map

    raw = "Lead\n{{Portal|X}}\nText\n== Next ==\n* Entry"
    processed = "Lead\nText\n\n== Next ==\n* Entry"
    assert _assembly_line_map(raw, processed)[5] == 5
    assert _assembly_line_map(raw, processed)[2] == 3
    assert 3 not in _assembly_line_map(raw, processed)


def test_unused_list_refs_are_pruned_by_group():
    from wiki_translation_harness.reference_fixes import drop_unused_list_ref_definitions

    text = (
        '<ref name="used" group="note"/>'
        '{{Reflist|group=note|refs=<ref name="used">Keep</ref><ref name="extra">Drop</ref>}}'
        '<references><ref name="used">Different group</ref></references>'
    )
    repaired, count = drop_unused_list_ref_definitions(text)
    assert count == 2
    assert '<ref name="used">Keep</ref>' in repaired
    assert "Drop" not in repaired
    assert "Different group" not in repaired
    assert drop_unused_list_ref_definitions(repaired) == (repaired, 0)


def test_missing_group_renderer_is_added_only_once():
    from wiki_translation_harness.reference_fixes import add_missing_ref_group_renderers

    text = '<ref group="sources">A</ref><ref group="note">B</ref>{{Reflist|group=note}}'
    repaired, count = add_missing_ref_group_renderers(text)
    assert count == 1
    assert repaired.endswith('<references group="sources" />\n')
    assert add_missing_ref_group_renderers(repaired) == (repaired, 0)


@pytest.mark.parametrize(
    "identifier",
    [
        "[[File:London MMB »1E6 Lightning.jpg|thumb|",
        "\nSkeda:Jubilee Campus MMB «62 Melton Hall.jpg|",
        "|image = Стадион «Лукойл Арена».jpg\n",
        "[[Michael „Mike“ Example|",
        "|url=https://example.org/«a» ",
        "{{ill|Shembull|de|Die „Welle“|lt=",
    ],
)
def test_normalize_double_quotes_leaves_identifiers_alone(identifier):
    from wiki_translation_harness.pipeline import normalize_double_quotes

    text = identifier + "«Djalli ideal»"
    assert normalize_double_quotes(text) == identifier + '"Djalli ideal"'
