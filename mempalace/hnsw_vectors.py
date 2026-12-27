"""Read the vectors that survive in a damaged Chroma HNSW segment.

``repair --mode from-sqlite --reuse-vectors`` uses this to skip re-embedding.
What usually breaks in a segment is the bookkeeping around the vectors (the
label map, the counts, the write-ahead log), not ``data_level0.bin`` itself.

A wrong vector is worse than a slow rebuild, because nothing later would
notice it. A drawer's vector is therefore used only when every check holds:

* the binary layout is the one this module knows;
* the drawer and its HNSW label name each other, one to one, and exactly one
  live element carries that label;
* the drawer has not changed since the segment was last flushed;
* its text is byte for byte the text that is being rebuilt.

Anything else is a miss, and the caller embeds that drawer as usual. The caller
must also compare a sample with the current model (:func:`vectors_match`).

Files are only read. No chromadb client is opened and hnswlib is not needed.
"""

import hashlib
import os
import random
import sqlite3
import struct
from collections import Counter
from typing import Optional

import numpy as np

from .backends._inproc_sqlite import open_reader
from .backends.chroma import (
    _load_hnsw_metadata_stable,
    _persisted_metadata_value,
    _segment_signature,
    _vector_segment_id,
)

# chroma-hnswlib header.bin, persistence version 1: version, offset_level0,
# max_elements, element count, bytes per element, label offset, vector offset.
_HEADER = struct.Struct("<i6Q")
_PERSISTENCE_VERSION = 1
_LABEL_BYTES = 8
_FLOAT_BYTES = 4
# hnswlib flags a deleted element in the third byte of its link-list header.
_DELETE_FLAG_OFFSET = 2
_DELETE_FLAG = 0x01

MIN_SAMPLE_SIMILARITY = 0.9999


class VectorsUnavailableError(Exception):
    """The segment holds no vectors that can be trusted; the message says why."""


def _digest(document: str) -> bytes:
    return hashlib.sha256(document.encode("utf-8", "surrogatepass")).digest()


class SegmentVectors:
    """Vectors of one collection, looked up by drawer id and exact text."""

    def __init__(self, seg_dir, signature, elements, vector_offset, dimension, rows):
        self._seg_dir = seg_dir
        self._signature = signature
        self._elements = elements
        self._vector_offset = vector_offset
        self._dimension = dimension
        # drawer id -> (element row, digest of the document), oldest write first
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def lookup(self, ids: list[str], documents: list[str]) -> list[Optional[np.ndarray]]:
        """Return one vector per drawer, or ``None`` where it must be embedded."""
        found: list[Optional[np.ndarray]] = []
        for drawer_id, document in zip(ids, documents):
            row, digest = self._rows.get(drawer_id, (None, None))
            if row is None or digest != _digest(document):
                found.append(None)
                continue
            end = self._vector_offset + self._dimension * _FLOAT_BYTES
            vector = self._elements[row, self._vector_offset : end].copy().view("<f4")
            norm = float(np.linalg.norm(vector))
            found.append(vector if np.isfinite(norm) and norm > 0 else None)
        # A live writer flushes into these files in place. Checked after the
        # copy, so vectors read from a changed file never leave this method.
        if _segment_signature(self._seg_dir) != self._signature:
            return [None] * len(found)
        return found

    def sample_ids(self, size: int = 128) -> list[str]:
        """Ids to compare with the model: the newest writes, plus a random draw.

        A torn flush damages the end of a segment first, so a random draw alone
        would often miss it in a large palace.
        """
        ids = list(self._rows)
        if len(ids) <= size:
            return ids
        newest = size // 2
        return ids[-newest:] + random.sample(ids[:-newest], size - newest)


def vectors_match(stored: list[np.ndarray], fresh) -> bool:
    """Whether every stored vector equals the model's own, up to its length."""
    if len(stored) != len(fresh):
        return False
    for old, new in zip(stored, fresh):
        old = np.asarray(old, dtype=np.float64)
        new = np.asarray(new, dtype=np.float64)
        if old.shape != new.shape:
            return False
        norms = np.linalg.norm(old) * np.linalg.norm(new)
        # Written so that a NaN counts as a mismatch.
        if not (norms > 0 and np.dot(old, new) / norms >= MIN_SAMPLE_SIMILARITY):
            return False
    return True


def _read_layout(seg_dir: str) -> tuple[int, int, int, int]:
    """Return ``(count, element size, label offset, vector offset)``."""
    with open(os.path.join(seg_dir, "header.bin"), "rb") as handle:
        raw = handle.read(_HEADER.size)
    if len(raw) != _HEADER.size:
        raise VectorsUnavailableError("header.bin is truncated")
    version, level0, capacity, count, size, label_offset, vector_offset = _HEADER.unpack(raw)
    vector_bytes = label_offset - vector_offset
    if (
        version != _PERSISTENCE_VERSION
        or level0 != 0
        or not 0 < count <= capacity
        or vector_offset <= _DELETE_FLAG_OFFSET
        or vector_bytes <= 0
        or vector_bytes % _FLOAT_BYTES
        or size != label_offset + _LABEL_BYTES
    ):
        raise VectorsUnavailableError("header.bin does not have the expected layout")
    if os.path.getsize(os.path.join(seg_dir, "data_level0.bin")) < count * size:
        raise VectorsUnavailableError("data_level0.bin is shorter than header.bin says")
    return count, size, label_offset, vector_offset


def _read_label_map(seg_dir: str) -> dict[str, int]:
    """Return ``{drawer id: label}`` for the pairs both saved maps agree on."""
    _, persisted = _load_hnsw_metadata_stable(os.path.join(seg_dir, "index_metadata.pickle"))
    id_to_label = _persisted_metadata_value(persisted, "id_to_label")
    label_to_id = _persisted_metadata_value(persisted, "label_to_id")
    if not isinstance(id_to_label, dict) or not isinstance(label_to_id, dict):
        raise VectorsUnavailableError("index_metadata.pickle could not be read")
    # Two concurrent writers can give one label to two drawers. label_to_id
    # keeps only one of them, so the claims have to be counted here.
    claims = Counter(id_to_label.values())
    return {
        drawer_id: label
        for drawer_id, label in id_to_label.items()
        if claims[label] == 1 and label_to_id.get(label) == drawer_id
    }


def _read_flushed_documents(
    palace_path: str, collection_name: str, segment_id: str, max_sane_seq_id: int
) -> list[tuple[str, bytes]]:
    """Return ``(drawer id, digest)`` for drawers unchanged since the last flush.

    Chroma applies a write to the drawer rows at once, but to the HNSW files
    only every ``hnsw:sync_threshold`` writes. Until then an updated drawer has
    its new text in SQLite and its old vector in the segment.
    """
    conn = open_reader(os.path.join(palace_path, "chroma.sqlite3"))
    try:
        flushed = conn.execute(
            "SELECT seq_id FROM max_seq_id WHERE segment_id = ?", (segment_id,)
        ).fetchone()
        if flushed is None or not isinstance(flushed[0], int) or flushed[0] > max_sane_seq_id:
            raise VectorsUnavailableError("the last flush of the index is not recorded")
        return [
            (drawer_id, _digest(document))
            for drawer_id, document in conn.execute(
                """
                SELECT e.embedding_id, em.string_value
                FROM embeddings e
                JOIN segments s ON e.segment_id = s.id AND s.scope = 'METADATA'
                JOIN collections c ON s.collection = c.id
                JOIN embedding_metadata em ON em.id = e.id AND em.key = 'chroma:document'
                WHERE c.name = ? AND em.string_value IS NOT NULL
                  AND typeof(e.seq_id) = 'integer' AND e.seq_id <= ?
                ORDER BY e.seq_id
                """,
                (collection_name, flushed[0]),
            )
        ]
    finally:
        conn.close()


def load_segment_vectors(
    palace_path: str, collection_name: str, *, max_sane_seq_id: int
) -> SegmentVectors:
    """Index the reusable vectors of ``collection_name``.

    ``max_sane_seq_id`` rejects a corrupted flush position, which would make
    every stale vector look current.

    Raises :class:`VectorsUnavailableError` when none can be used.
    """
    segment_id = _vector_segment_id(palace_path, collection_name)
    seg_dir = os.path.join(palace_path, segment_id or "")
    if segment_id is None or not os.path.isfile(os.path.join(seg_dir, "data_level0.bin")):
        raise VectorsUnavailableError("the collection has no saved index")

    signature = _segment_signature(seg_dir)
    try:
        count, size, label_offset, vector_offset = _read_layout(seg_dir)
        label_of = _read_label_map(seg_dir)
        documents = _read_flushed_documents(
            palace_path, collection_name, segment_id, max_sane_seq_id
        )
        elements = np.memmap(
            os.path.join(seg_dir, "data_level0.bin"), dtype=np.uint8, mode="r", shape=(count, size)
        )
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise VectorsUnavailableError(f"the old index could not be read: {exc}") from exc

    labels = elements[:, label_offset : label_offset + _LABEL_BYTES].copy().view("<u8").ravel()
    deleted = (elements[:, _DELETE_FLAG_OFFSET] & _DELETE_FLAG).astype(bool)
    unique, first_row, seen = np.unique(labels, return_index=True, return_counts=True)
    usable = (seen == 1) & ~deleted[first_row]
    row_of = dict(zip(unique[usable].tolist(), first_row[usable].tolist()))

    rows = {}
    for drawer_id, digest in documents:
        row = row_of.get(label_of.get(drawer_id))
        if row is not None:
            rows[drawer_id] = (row, digest)
    if not rows:
        raise VectorsUnavailableError("no vector could be matched to an unchanged drawer")
    dimension = (label_offset - vector_offset) // _FLOAT_BYTES
    return SegmentVectors(seg_dir, signature, elements, vector_offset, dimension, rows)
