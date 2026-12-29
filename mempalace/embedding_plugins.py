"""Embedding providers installed as separate packages.

A package declares a zero-argument factory under the ``mempalace.embeddings``
entry-point group::

    # pyproject.toml of mempalace-acme
    [project.entry-points."mempalace.embeddings"]
    acme-1024-v1 = "mempalace_acme:create_provider"

and the user selects it with ``embedding_model = "plugin:acme-1024-v1"``.
Installing a package never activates it: only the selected entry point is
imported, and only when something needs vectors.

The selection string is also the identity a palace records, so it has to name
the vector space. A provider whose vectors change (another model, dimension
or normalization) ships under a new entry-point name.

See ``docs/embedding-plugins.md`` for the provider contract.
"""

from __future__ import annotations

import re
from importlib import metadata

ENTRY_POINT_GROUP = "mempalace.embeddings"
PLUGIN_PREFIX = "plugin:"

# Names are compared lowercased, like every other ``embedding_model`` value.
_PLUGIN_NAME = re.compile(r"[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?")


def is_plugin_model(model) -> bool:
    """Whether a resolved ``embedding_model`` selects an installed provider."""
    return isinstance(model, str) and model.startswith(PLUGIN_PREFIX)


def valid_plugin_model(model: str) -> bool:
    """Whether ``model`` is a well-formed ``plugin:<name>`` (it may not be installed)."""
    return (
        is_plugin_model(model) and _PLUGIN_NAME.fullmatch(model[len(PLUGIN_PREFIX) :]) is not None
    )


def load_plugin_provider(model: str):
    """Build the provider ``model`` selects, or raise saying why it cannot be used.

    Exactly one installed distribution must declare the name: with two, the
    vector space would depend on ``sys.path`` order.
    """
    name = model[len(PLUGIN_PREFIX) :]
    matches = [
        entry
        for entry in metadata.entry_points(group=ENTRY_POINT_GROUP)
        if entry.name.strip().lower() == name
    ]
    if len(matches) != 1:
        raise LookupError(
            f"expected one {ENTRY_POINT_GROUP!r} entry point named {name!r}, "
            f"found {len(matches)}. Install exactly one package that provides it "
            "in the Python environment that runs MemPalace, then restart MemPalace"
        )
    provider = matches[0].load()()
    _check_provider(provider, model)
    return provider


def _check_provider(provider, model: str) -> None:
    """Refuse a provider that would fail, or mislabel vectors, after the first write."""
    if not callable(provider):
        raise TypeError(f"the factory returned {type(provider).__name__}, which is not callable")
    for method in ("name", "embed_query"):
        if not callable(getattr(provider, method, None)):
            raise TypeError(f"the provider has no {method}() method")
    identity = getattr(provider, "identity", None)
    if identity != model:
        raise ValueError(f"the provider's identity is {identity!r}; it must be {model!r}")
    dimension = getattr(provider, "dimension", None)
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError(f"the provider's dimension is {dimension!r}; it must be a positive int")
