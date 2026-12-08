"""Offline tests: no API key or embedding-model download needed."""

import hashlib
from types import SimpleNamespace

import pytest

from atm import config
from atm.answer import NOT_FOUND, ask, build_user_message
from atm.ingest import Page, build_index, chunk_page, load_file
from atm.retrieve import search


class HashEmbedding:
    """Deterministic bag-of-words embedding so tests run without downloading a model."""

    DIM = 256

    def __call__(self, input):
        out = []
        for text in input:
            vec = [0.0] * self.DIM
            for word in text.lower().split():
                word = word.strip(".,:;()[]")
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
            out.append(vec)
        return out

    def embed_query(self, input):
        return self(input)

    @staticmethod
    def name():
        return "hash-test"

    def is_legacy(self):
        return False

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEmbedding()


SAMPLE = config.SAMPLES_DIR / "cp200-pump-manual.md"


def test_markdown_sections_keep_their_heading():
    pages = load_file(SAMPLE)
    locations = [p.location for p in pages]
    assert "section: Mechanical Seal Replacement" in locations
    assert pages[0].title.startswith("CP-200")


def test_chunks_overlap_and_keep_location():
    page = Page("doc", "Doc", "p. 3", "word " * 1000)
    chunks = chunk_page(page, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(c.location == "p. 3" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


@pytest.fixture
def collection(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    emb = HashEmbedding()
    build_index(config.SAMPLES_DIR, embedding_function=emb)
    from atm.retrieve import get_collection

    return get_collection(embedding_function=emb)


def test_search_finds_the_right_section(collection):
    hits = search("impeller nut torque ft-lb", k=3, collection=collection)
    assert any(h.location == "section: Mechanical Seal Replacement" for h in hits)


class FakeClient:
    def __init__(self, reply):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.reply = reply

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            model=kwargs["model"],
            content=[SimpleNamespace(type="text", text=self.reply)],
        )


def test_ask_sends_numbered_excerpts_and_returns_sources(collection):
    client = FakeClient("Torque it to 45 ft-lb [1].")
    result = ask("impeller nut torque", k=3, client=client, collection=collection)
    sent = client.calls[0]["messages"][0]["content"]
    assert "[1] (" in sent and "Question: impeller nut torque" in sent
    assert result.found and len(result.sources) == 3


def test_not_found_is_detected(collection):
    result = ask("warranty period", k=2, client=FakeClient(NOT_FOUND), collection=collection)
    assert not result.found


def test_user_message_format():
    from atm.retrieve import Hit

    msg = build_user_message("q?", [Hit("text", "Manual", "p. 2", "m", 0.1)])
    assert "[1] (Manual, p. 2)\ntext" in msg


def test_manifest_matches_hand_downloaded_file_names():
    from pathlib import Path

    from atm.ingest import machine_for, title_for

    mill = Path("english---mill-ngc---operator's-manual---2022.pdf")
    assert title_for(mill).startswith("Haas Mill")
    assert machine_for(mill) == "haas-mill"
    assert machine_for(Path("OSHA3120.pdf")) == "general-safety"
    assert title_for(Path("29 CFR 1910.147 (up to date).pdf")).startswith("29 CFR 1910.147")
    assert machine_for(Path("some-other-manual.pdf")) == "other"


def test_table_of_contents_chunks_are_skipped():
    toc = "\n".join(f"Section {i} ........................ {i}" for i in range(10))
    assert chunk_page(Page("doc", "Doc", "PDF p. 1", toc)) == []


def test_search_can_filter_by_machine(collection):
    hits = search("impeller nut torque", k=3, collection=collection, machines=["haas-mill"])
    assert hits == []
    hits = search("impeller nut torque", k=3, collection=collection, machines=["other"])
    assert len(hits) == 3


def test_partial_answer_mentioning_not_found_still_counts_as_found():
    from atm.answer import Answer

    assert not Answer(NOT_FOUND).found
    assert Answer(f"Grease it weekly [1]. The grease type: {NOT_FOUND}").found


def test_wrong_manuals_folder_fails_loudly(tmp_path, monkeypatch):
    from atm.ingest import ManualsFolderError, default_source

    monkeypatch.setattr(config, "MANUALS_DIR", tmp_path / "missing")
    monkeypatch.setattr(config, "MANUALS_DIR_SET", True)
    with pytest.raises(ManualsFolderError):
        default_source()
    monkeypatch.setattr(config, "MANUALS_DIR_SET", False)
    assert default_source() == config.SAMPLES_DIR


def test_keyword_search_matches_exact_terms():
    from atm.retrieve import BM25, tokenize

    assert "[offset]" not in tokenize("Press [OFFSET]") and "offset" in tokenize("Press [OFFSET]")
    assert "1910.147" in tokenize("29 CFR 1910.147")
    bm = BM25(["grease the chuck weekly", "spindle warm-up program", "tailstock pressure 120 psi"])
    scores = bm.scores("tailstock psi")
    assert scores.index(max(scores)) == 2


def test_detect_machines():
    from atm.retrieve import detect_machines

    assert detect_machines("How often should I grease the lathe chuck?") == ["haas-lathe", "general-safety"]
    assert detect_machines("Spindle speed on a VF-2 mill?") == ["haas-mill", "general-safety"]
    assert detect_machines("Who may remove a lock?") is None
    assert detect_machines("Mill versus lathe coolant?") is None


def test_hybrid_search_finds_the_right_section(collection):
    hits = search("impeller nut torque ft-lb", k=3, collection=collection, mode="hybrid")
    assert any(h.location == "section: Mechanical Seal Replacement" for h in hits)
    assert len({(h.location, h.text) for h in hits}) == len(hits)  # no duplicates after fusion


def test_auto_machine_filter_is_skipped_when_that_machine_is_not_indexed(collection):
    # The sample index has no lathe manual, so naming a lathe must not filter everything out.
    hits = search("lathe impeller nut torque", k=3, collection=collection, auto_machine=True)
    assert len(hits) == 3
