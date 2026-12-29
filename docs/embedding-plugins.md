# Embedding provider plugins

MemPalace can embed with a provider that lives in its own Python package. Use
one for a model or service the built-in choices do not cover, without editing
the installed `mempalace` package.

## Use a provider

1. Install the provider package in the Python environment that runs MemPalace.
   The CLI, the MCP server and any hub or daemon all need it.
2. Select it by its entry-point name, in `config.json` or with
   `MEMPALACE_EMBEDDING_MODEL`:

   ```json
   { "embedding_model": "plugin:acme-1024-v1" }
   ```

3. For a palace that already holds drawers, re-embed them with
   `mempalace repair rebuild-index`. The new vectors are not comparable with
   the old ones.

Installing a package does not activate it, and MemPalace imports only the
provider you select. If the package is missing, or two packages declare the
same name, writes and searches stop with an error. MemPalace does not fall
back to another model.

A provider runs as normal Python code inside MemPalace. If it calls a remote
service, that service receives your drawer text and queries, so install only
providers you trust.

## Write a provider

Declare a factory that takes no arguments:

```toml
[project.entry-points."mempalace.embeddings"]
acme-1024-v1 = "mempalace_acme:create_provider"
```

Names are case-insensitive and may use letters, digits, `.`, `_` and `-`.

```python
class AcmeProvider:
    identity = "plugin:acme-1024-v1"
    dimension = 1024

    def name(self):
        return "acme-1024-v1"

    def __call__(self, input):
        """Return one vector per document in the list `input`."""

    def embed_query(self, input):
        """Return one vector per query in the list `input`."""


def create_provider():
    return AcmeProvider()
```

| Member | Required | Meaning |
|---|---|---|
| `identity` | Yes | The full selection string. The palace records it. |
| `dimension` | Yes | Vector width, a positive integer. |
| `name()` | Yes | A stable name for ChromaDB. |
| `__call__(input)` | Yes | Embeds documents. |
| `embed_query(input)` | Yes | Embeds search queries. |
| `modalities` | For media | `text` plus any of `vision`, `audio`, `video`, joined with `+`; or `all`. |
| `embed_media(path, media_type)` | For media | Returns one vector for a local `image`, `audio` or `video` file. |
| `embed_code_query(input)` | For `--query-task code` | Embeds code search queries. |

- **The name identifies the vector space.** When the model, dimension or
  normalization changes, publish the provider under a new entry-point name.
  MemPalace then refuses to mix the two in one palace.
- **Keep the factory cheap.** Load weights and open connections on the first
  embed, because opening a palace builds the provider.
- **Read your own settings.** MemPalace passes none. Batching, rate limits,
  retries and credentials belong to the provider.
- **Be thread-safe.** One instance serves the whole process, and the HTTP
  server embeds from several threads.
- **Do not log document text or credentials.**
