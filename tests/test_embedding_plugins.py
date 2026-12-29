"""Installed providers can serve CLI, MCP and media without patching MemPalace."""

import threading
from importlib import metadata

import pytest

from mempalace import embedding
from mempalace.config import MempalaceConfig

MODEL = "plugin:demo-64-v1"


class DemoProvider:
    identity = MODEL
    dimension = 64
    modalities = "text+vision"

    def name(self):
        return "demo-64-v1"

    def __call__(self, input):
        return [[0.0, 1.0] + [0.0] * 62 for _ in input]

    def embed_query(self, input):
        return [[1.0] + [0.0] * 63 for _ in input]

    def embed_media(self, path, media_type):
        assert media_type == "image"
        return [1.0] + [0.0] * 63


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPALACE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("MEMPALACE_EMBEDDING_MODEL", MODEL)
    monkeypatch.setattr(embedding, "_EF_CACHE", {})
    monkeypatch.syspath_prepend(str(tmp_path))
    info = tmp_path / "demo-1.dist-info"
    info.mkdir()
    entries = info / "entry_points.txt"
    entries.write_text(
        f"[mempalace.embeddings]\ndemo-64-v1 = {__name__}:DemoProvider\n"
        "unrelated = missing_module:factory\n"
    )
    return entries


def test_plugin_selection_is_lazy_and_preserves_identity(plugin, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("model resolution must not import plugins or inspect device providers")

    monkeypatch.setattr(metadata.EntryPoint, "load", unexpected)
    monkeypatch.setattr(embedding, "_resolve_providers", unexpected)
    assert MempalaceConfig().embedding_model == MODEL
    assert embedding.current_model_name(MODEL.upper()) == MODEL
    assert embedding._normalize_stored_model_name(MODEL) == MODEL
    assert embedding.describe_device() == MODEL


def test_plugin_cache_and_dimension(plugin):
    assert embedding.current_model_name() == MODEL
    provider = embedding.configured_embedding_function()
    assert isinstance(provider, DemoProvider)
    assert embedding.get_embedding_function(model=MODEL) is provider
    assert embedding.get_embedder_identity().dimension == 64
    assert embedding.clear_embedding_cache() == 1
    assert embedding.get_embedding_function() is not provider


@pytest.mark.parametrize("name", ["plugin:", "plugin:../demo", "plugin:demo:factory"])
def test_malformed_plugin_never_falls_back(name):
    with pytest.raises(embedding.UnknownEmbeddingModelError):
        embedding.current_model_name(name)


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_duplicate_provider_refuses_to_embed(plugin, monkeypatch, count):
    assert embedding.current_model_name() == MODEL
    entry = metadata.EntryPoint(
        name="demo-64-v1", value="missing:factory", group="mempalace.embeddings"
    )
    monkeypatch.setattr(metadata, "entry_points", lambda **kw: [entry] * count)
    with pytest.raises(embedding.EmbeddingFunctionUnavailableError, match=f"found {count}"):
        embedding.configured_embedding_function()


def test_reject_invalid_factory_result_and_retry(plugin):
    assert embedding.current_model_name() == MODEL
    original = plugin.read_text()
    plugin.write_text("[mempalace.embeddings]\ndemo-64-v1 = builtins:list\n")
    with pytest.raises(embedding.EmbeddingFunctionUnavailableError, match="callable"):
        embedding.configured_embedding_function()
    plugin.write_text(original)
    assert isinstance(embedding.configured_embedding_function(), DemoProvider)


@pytest.mark.parametrize("backend", ["sqlite_exact", "chroma"])
def test_plugin_text_and_media_round_trip(plugin, tmp_path, monkeypatch, backend):
    from mempalace.media import asset_from_path, store_media_asset
    from mempalace.palace import get_collection
    from mempalace.searcher import search_memories

    monkeypatch.setenv("MEMPALACE_BACKEND", backend)
    assert embedding.current_model_name() == MODEL
    palace = str(tmp_path / "palace")
    drawers = get_collection(palace)
    drawers.upsert(ids=["doc"], documents=["picture notes"], metadatas=[{"wing": "demo"}])
    assert drawers.get_stored_embedder_identity().model_name == MODEL
    image = tmp_path / "screen.png"
    image.write_bytes(b"placeholder")
    asset = asset_from_path(image, source_root=tmp_path, media_type="image", project="demo")
    assert store_media_asset(asset, palace) == 1
    found = search_memories("screen", palace, include_media=True)
    assert not found.get("error"), found
    assert [hit["result_type"] for hit in found["results"]] == ["asset", "text"]


def _swap_factory(plugin, monkeypatch, factory):
    entry = metadata.EntryPoint("demo-64-v1", "unused:factory", "mempalace.embeddings")
    monkeypatch.setattr(metadata.EntryPoint, "load", lambda self: factory)
    monkeypatch.setattr(metadata, "entry_points", lambda **kw: [entry])


@pytest.mark.parametrize(
    "attribute, value, message",
    [
        ("identity", "plugin:other", "identity"),
        ("dimension", 0, "dimension"),
        ("dimension", True, "dimension"),
        ("embed_query", None, "embed_query"),
        ("name", "demo", "name"),
    ],
)
def test_provider_breaking_the_contract_is_refused(plugin, monkeypatch, attribute, value, message):
    _swap_factory(plugin, monkeypatch, type("Broken", (DemoProvider,), {attribute: value}))
    with pytest.raises(embedding.EmbeddingFunctionUnavailableError, match=message) as caught:
        embedding.configured_embedding_function()
    assert caught.value.model == MODEL
    assert embedding.model_error_result(caught.value)["error_class"] == (
        "EmbeddingFunctionUnavailableError"
    )


def test_factory_may_wrap_a_builtin_model(plugin, monkeypatch):
    class Wrapper(DemoProvider):
        def __init__(self):
            self.inner = embedding.get_embedding_function(device="cpu", model="minilm")

    _swap_factory(plugin, monkeypatch, Wrapper)
    built = []
    # A daemon thread, so a deadlock on the cache lock fails instead of hanging.
    worker = threading.Thread(
        target=lambda: built.append(embedding.configured_embedding_function()), daemon=True
    )
    worker.start()
    worker.join(30)
    assert built and built[0].inner is not None


def test_clearing_the_cache_leaves_a_provider_in_use_intact(plugin, monkeypatch):
    class Stateful(DemoProvider):
        def __init__(self):
            self._model = "remote-model"

    _swap_factory(plugin, monkeypatch, Stateful)
    provider = embedding.configured_embedding_function()
    assert embedding.clear_embedding_cache() == 1
    assert provider._model == "remote-model"


def test_missing_provider_never_writes_other_vectors(plugin, tmp_path, monkeypatch):
    from mempalace.palace import get_collection

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    plugin.unlink()
    drawers = get_collection(str(tmp_path / "palace"))
    with pytest.raises(embedding.EmbeddingFunctionUnavailableError, match="found 0"):
        drawers.upsert(ids=["doc"], documents=["notes"], metadatas=[{"wing": "demo"}])
    assert drawers.count() == 0


def _chroma_palace_from_default_model(palace):
    """A palace Chroma's own default model built, with no recorded identity."""
    import chromadb

    from mempalace.backends.chroma import ChromaBackend

    palace.mkdir()
    client = chromadb.PersistentClient(path=str(palace))
    client.create_collection("mempalace_drawers", metadata={"hnsw:space": "cosine"}).add(
        ids=["doc"],
        documents=["verbatim notes"],
        metadatas=[{"wing": "demo", "room": "general"}],
        embeddings=[[1.0] + [0.0] * 383],
    )
    del client
    ChromaBackend().close()


def test_rebuild_index_moves_an_existing_palace_to_a_plugin(plugin, tmp_path):
    from mempalace import repair
    from mempalace.palace import get_collection

    palace = tmp_path / "palace"
    _chroma_palace_from_default_model(palace)
    repair.rebuild_index(str(palace))

    drawers = get_collection(str(palace), create=False)
    assert drawers.get_stored_embedder_identity().model_name == MODEL
    row = drawers.get(ids=["doc"], include=["documents", "embeddings"])
    assert row.documents == ["verbatim notes"]
    assert len(row.embeddings[0]) == 64


def test_switching_away_from_a_plugin_is_refused(plugin, tmp_path, monkeypatch):
    from mempalace.backends.base import EmbedderIdentityMismatchError
    from mempalace.palace import get_collection

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace = str(tmp_path / "palace")
    get_collection(palace).upsert(ids=["doc"], documents=["notes"], metadatas=[{"wing": "demo"}])
    monkeypatch.setenv("MEMPALACE_EMBEDDING_MODEL", "minilm")
    with pytest.raises(EmbedderIdentityMismatchError, match=MODEL):
        get_collection(palace)


def test_unrecorded_vectors_are_not_assumed_to_be_the_plugins(plugin, tmp_path, monkeypatch):
    from mempalace.backends.base import EmbedderIdentityMismatchError
    from mempalace.palace import get_collection

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace = str(tmp_path / "palace")
    get_collection(palace, _skip_identity_check=True).upsert(
        ids=["doc"], documents=["notes"], metadatas=[{"wing": "demo"}]
    )
    with pytest.raises(EmbedderIdentityMismatchError, match=MODEL):
        get_collection(palace)


def test_media_needs_the_providers_modality(plugin, monkeypatch):
    from mempalace.media import MediaAssetSetupError, _validate_provider

    assert isinstance(_validate_provider("image"), DemoProvider)
    with pytest.raises(MediaAssetSetupError, match="audio"):
        _validate_provider("audio")


def test_code_search_needs_a_code_query_encoder(plugin, tmp_path, monkeypatch):
    from mempalace.palace import get_collection
    from mempalace.searcher import search_memories

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace = str(tmp_path / "palace")
    get_collection(palace).upsert(ids=["doc"], documents=["def f()"], metadatas=[{"wing": "demo"}])
    assert "embed_code_query" in search_memories("f", palace, query_task="code")["error"]
    monkeypatch.setattr(DemoProvider, "embed_code_query", DemoProvider.embed_query, raising=False)
    assert len(search_memories("f", palace, query_task="code")["results"]) == 1


def test_init_records_a_plugin_and_still_refuses_unknown_names(
    plugin, tmp_path, monkeypatch, capsys
):
    from mempalace import cli

    chosen = []
    monkeypatch.setattr(cli, "cmd_init", lambda args: chosen.append(args.embedding_model))
    monkeypatch.setattr(
        "sys.argv", ["mempalace", "init", str(tmp_path), "--embedding-model", MODEL]
    )
    cli.main()
    assert chosen == [MODEL]
    for bad in ("nonsense", "plugin:", "plugin:../x"):
        monkeypatch.setattr(
            "sys.argv", ["mempalace", "init", str(tmp_path), "--embedding-model", bad]
        )
        with pytest.raises(SystemExit):
            cli.main()
        assert "invalid choice" in capsys.readouterr().err


def test_bare_plugin_is_refused_with_the_expected_form():
    with pytest.raises(embedding.UnknownEmbeddingModelError, match="plugin:<name>"):
        embedding.current_model_name("plugin")
