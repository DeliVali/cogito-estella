__version__ = "0.21.0"


def __getattr__(name):
    # lazy: `import cogito_estella` stays free; `from cogito_estella import Estella` loads it
    if name == "Estella":
        from cogito_estella.estella import Estella
        return Estella
    if name == "Memory":
        from cogito_estella.memory import Memory
        return Memory
    raise AttributeError(name)
