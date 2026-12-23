"""MCP server: knowledge-graph memory over documents, persisted per project."""
__all__ = ["GraphStore", "IngestResult", "main"]


def __getattr__(name):
    # lazy: the memory reads this package's word index and must not load the server with it
    if name == "main":
        from cogito_estella.mcp.server import main
        return main
    if name in ("GraphStore", "IngestResult"):
        from cogito_estella.mcp import store
        return getattr(store, name)
    raise AttributeError(name)
