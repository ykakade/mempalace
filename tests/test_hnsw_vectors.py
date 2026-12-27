"""``repair --mode from-sqlite --reuse-vectors``: reuse what survives in the old index.

The palaces are written by real chromadb, so the tests also pin the on-disk
layout that ``mempalace.hnsw_vectors`` depends on.
"""

import argparse
import gc
import os
import pickle
import sqlite3
import struct
from contextlib import closing

import numpy as np
import pytest

from mempalace import hnsw_vectors, repair
from mempalace.backends.base import PalaceRef
from mempalace.backends.chroma import (
    ChromaBackend,
    _clear_chroma_system_cache,
    _SafePersistentDataUnpickler,
    _vector_segment_id,
)
from mempalace.cli import cmd_repair

NAME = "mempalace_drawers"
FLUSHED = 20
ROWS = 23


class _RecordingEmbedder:
    """Deterministic embedder that remembers each document it was asked for."""

    def __init__(self, seed="model-a"):
        self.seed = seed
        self.seen = []

    @staticmethod
    def name():
        return "default"

    @staticmethod
    def build_from_config(config):
        return _RecordingEmbedder()

    @staticmethod
    def validate_config(config):
        return

    def get_config(self):
        return {}

    def is_legacy(self):
        return False

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]

    def vector(self, text):
        rng = np.random.default_rng(list(f"{self.seed}|{text}".encode()))
        vector = rng.normal(size=16)
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    def embed_query(self, input):  # noqa: A002
        return self(input)

    def __call__(self, input):  # noqa: A002
        self.seen.extend(input)
        return [self.vector(text) for text in input]


@pytest.fixture
def use_embedder(monkeypatch):
    def _use(embedder):
        monkeypatch.setattr(
            ChromaBackend, "_resolve_embedding_function", staticmethod(lambda **_: embedder)
        )
        return embedder

    return _use


def _write(palace, edit=None):
    """Write 23 drawers one by one: chroma flushes the first 20 to the segment."""
    backend = ChromaBackend()
    try:
        col = backend.get_collection(
            palace=PalaceRef(id=str(palace), local_path=str(palace)),
            collection_name=NAME,
            create=True,
            options={"sync_threshold": 10, "batch_size": 5},
        )
        for i in range(ROWS):
            col.upsert(ids=[f"d{i}"], documents=[f"text {i}"], metadatas=[{"wing": "w"}])
        if edit is not None:
            edit(col)
    finally:
        backend.close()
        _clear_chroma_system_cache()
        gc.collect()


@pytest.fixture
def source(tmp_path, use_embedder):
    use_embedder(_RecordingEmbedder())
    palace = tmp_path / "source"
    _write(palace)
    return palace


def _segment(palace):
    return palace / _vector_segment_id(str(palace), NAME)


def _load(palace):
    return hnsw_vectors.load_segment_vectors(
        str(palace), NAME, max_sane_seq_id=repair.MAX_SEQ_ID_SANITY_THRESHOLD
    )


def _rebuild(source, dest, **kwargs):
    counts = repair.rebuild_from_sqlite(str(source), str(dest), **kwargs)
    _clear_chroma_system_cache()
    return counts


def _stored(palace):
    """``{id: (document, vector)}`` as chromadb returns them."""
    backend = ChromaBackend()
    try:
        got = backend.get_collection(str(palace), NAME).get(include=["documents", "embeddings"])
        return {
            drawer_id: (doc, np.asarray(vector))
            for drawer_id, doc, vector in zip(got.ids, got.documents, got.embeddings)
        }
    finally:
        backend.close()
        _clear_chroma_system_cache()


def _assert_vectors_belong_to_their_text(palace, embedder, expected=ROWS):
    stored = _stored(palace)
    assert len(stored) == expected
    for drawer_id, (doc, vector) in stored.items():
        assert np.allclose(vector, embedder.vector(doc), atol=1e-5), drawer_id


def _edit_pickle(palace, change):
    path = _segment(palace) / "index_metadata.pickle"
    data = _SafePersistentDataUnpickler.load(str(path))
    data = dict(data if isinstance(data, dict) else vars(data))
    change(data)
    path.write_bytes(pickle.dumps(data))


def test_only_drawers_without_a_flushed_vector_are_embedded(source, tmp_path, use_embedder, capsys):
    embedder = use_embedder(_RecordingEmbedder())
    # Keep the sample small so it cannot hide a full re-embed.
    with pytest.MonkeyPatch.context() as mp:
        original = hnsw_vectors.SegmentVectors.sample_ids
        mp.setattr(hnsw_vectors.SegmentVectors, "sample_ids", lambda self: original(self, 4))
        counts = _rebuild(source, tmp_path / "dest", reuse_vectors=True)

    assert counts[NAME] == ROWS
    assert len(embedder.seen) == 4 + (ROWS - FLUSHED)
    assert set(embedder.seen) >= {"text 20", "text 21", "text 22"}
    assert "reused 20 vectors, embedded 3 rows" in capsys.readouterr().out
    _assert_vectors_belong_to_their_text(tmp_path / "dest", embedder)


def test_every_drawer_is_embedded_without_the_option(source, tmp_path, use_embedder):
    embedder = use_embedder(_RecordingEmbedder())
    _rebuild(source, tmp_path / "dest")
    assert sorted(embedder.seen) == sorted(f"text {i}" for i in range(ROWS))


def test_in_place_rebuild_reads_the_archived_index(source, use_embedder, capsys):
    embedder = use_embedder(_RecordingEmbedder())
    _rebuild(source, source, archive_existing_dest=True, reuse_vectors=True)
    assert "reused 20 vectors" in capsys.readouterr().out
    _assert_vectors_belong_to_their_text(source, embedder)


def test_drawer_updated_after_the_last_flush_does_not_keep_its_old_vector(tmp_path, use_embedder):
    embedder = use_embedder(_RecordingEmbedder())
    palace = tmp_path / "source"
    _write(
        palace,
        lambda col: col.upsert(ids=["d0"], documents=["new text"], metadatas=[{"wing": "w"}]),
    )

    vectors = _load(palace)
    assert len(vectors) == FLUSHED - 1
    # The segment does hold a vector for d0. It is the one for the old text.
    assert vectors.lookup(["d0", "d1"], ["new text", "text 1"])[0] is None

    _rebuild(palace, tmp_path / "dest", reuse_vectors=True)
    _assert_vectors_belong_to_their_text(tmp_path / "dest", embedder)


def test_text_that_differs_from_the_indexed_text_is_a_miss(source):
    vectors = _load(source)
    assert vectors.lookup(["d1", "d2"], ["text 1", "changed"])[1] is None
    assert vectors.lookup(["d1"], ["text 1"])[0] is not None


def test_another_embedding_model_turns_reuse_off(source, tmp_path, use_embedder, capsys):
    embedder = use_embedder(_RecordingEmbedder("model-b"))
    _rebuild(source, tmp_path / "dest", reuse_vectors=True)
    assert "does not match the current embedding model" in capsys.readouterr().out
    _assert_vectors_belong_to_their_text(tmp_path / "dest", embedder)


def test_drawers_that_share_a_label_are_embedded(source, tmp_path, use_embedder):
    def _collide(data):
        data["id_to_label"]["d5"] = data["id_to_label"]["d6"]

    _edit_pickle(source, _collide)
    vectors = _load(source)
    assert vectors.lookup(["d5", "d6", "d7"], ["text 5", "text 6", "text 7"])[:2] == [None, None]
    assert len(vectors) == FLUSHED - 2

    embedder = use_embedder(_RecordingEmbedder())
    _rebuild(source, tmp_path / "dest", reuse_vectors=True)
    _assert_vectors_belong_to_their_text(tmp_path / "dest", embedder)


def test_repeated_and_deleted_elements_are_not_used(source):
    path = _segment(source) / "data_level0.bin"
    header = (_segment(source) / "header.bin").read_bytes()
    _, _, _, _, size, label_offset, _ = struct.unpack_from("<i6Q", header)
    data = bytearray(path.read_bytes())
    # Element 1 takes the label of element 0; element 2 is flagged as deleted.
    data[size + label_offset : size + label_offset + 8] = data[label_offset : label_offset + 8]
    data[2 * size + 2] |= 1
    path.write_bytes(data)

    vectors = _load(source)
    found = vectors.lookup([f"d{i}" for i in range(4)], [f"text {i}" for i in range(4)])
    assert [vector is None for vector in found] == [True, True, True, False]


def _break_pickle(palace):
    (_segment(palace) / "index_metadata.pickle").write_bytes(b"not a pickle")


def _break_header(palace):
    path = _segment(palace) / "header.bin"
    raw = bytearray(path.read_bytes())
    struct.pack_into("<Q", raw, 28, 999)
    path.write_bytes(raw)


def _truncate_data(palace):
    path = _segment(palace) / "data_level0.bin"
    path.write_bytes(path.read_bytes()[:100])


def _remove_data(palace):
    os.unlink(_segment(palace) / "data_level0.bin")


def _poison_flush_position(palace):
    with closing(sqlite3.connect(palace / "chroma.sqlite3")) as conn, conn:
        conn.execute(
            "UPDATE max_seq_id SET seq_id = ? WHERE segment_id = ?",
            (1_230_000_000_000_000_000, _vector_segment_id(str(palace), NAME)),
        )


@pytest.mark.parametrize(
    "damage",
    [_break_pickle, _break_header, _truncate_data, _remove_data, _poison_flush_position],
)
def test_unusable_index_falls_back_to_embedding(source, tmp_path, use_embedder, capsys, damage):
    damage(source)
    with pytest.raises(hnsw_vectors.VectorsUnavailableError):
        _load(source)

    embedder = use_embedder(_RecordingEmbedder())
    assert _rebuild(source, tmp_path / "dest", reuse_vectors=True)[NAME] == ROWS
    assert "not reusing vectors" in capsys.readouterr().out
    assert len(embedder.seen) == ROWS


def test_flush_by_a_live_writer_stops_reuse(source):
    vectors = _load(source)
    path = _segment(source) / "data_level0.bin"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert vectors.lookup(["d1"], ["text 1"]) == [None]


def test_sample_always_covers_the_newest_writes(source):
    sample = _load(source).sample_ids(6)
    assert len(set(sample)) == 6
    assert {"d17", "d18", "d19"} <= set(sample)


@pytest.mark.parametrize(
    "fresh",
    [[[1.0, 0.02]], [[1.0, 0.0, 0.0]], [[float("nan"), 0.0]], [[0.0, 0.0]], []],
)
def test_vectors_match_rejects(fresh):
    assert not hnsw_vectors.vectors_match([np.array([1.0, 0.0])], fresh)


def test_vectors_match_ignores_length():
    assert hnsw_vectors.vectors_match([np.array([1.0, 0.0])], [[2.0, 0.0]])


def test_dry_run_embeds_nothing(source, tmp_path, use_embedder, capsys):
    embedder = use_embedder(_RecordingEmbedder())
    _rebuild(source, tmp_path / "dest", dry_run=True, reuse_vectors=True)
    assert "re-embedding those without a usable vector" in capsys.readouterr().out
    assert embedder.seen == []
    assert not (tmp_path / "dest").exists()


def _args(palace, **overrides):
    values = {"palace": str(palace), "mode": "from-sqlite", "source": None, "yes": True}
    return argparse.Namespace(**{**values, "reuse_vectors": True, **overrides})


def test_cli_passes_the_option_on(source, tmp_path, use_embedder, capsys):
    use_embedder(_RecordingEmbedder())
    cmd_repair(_args(tmp_path / "dest", source=str(source)))
    assert "reused 20 vectors" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["legacy", "max-seq-id", "fts-rebuild", "salvage-sqlite"])
def test_cli_refuses_the_option_in_other_modes(tmp_path, capsys, mode):
    with pytest.raises(SystemExit) as exit_info:
        cmd_repair(_args(tmp_path, mode=mode))
    assert exit_info.value.code == 2
    assert "--reuse-vectors only applies" in capsys.readouterr().out
