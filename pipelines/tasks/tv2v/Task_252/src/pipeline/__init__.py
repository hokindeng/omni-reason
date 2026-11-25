__all__ = ["generate"]


def __getattr__(name: str):
    if name != "generate":
        raise AttributeError(name)
    from .pipeline import generate

    return generate
