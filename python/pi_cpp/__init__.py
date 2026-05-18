"""Python entrypoints for pi.cpp."""

__all__ = [
    "FastWamOfflineRunner",
    "FastWamResult",
    "Pi05OfflineRunner",
    "Pi05Result",
    "SmolVlaOfflineRunner",
    "SmolVlaResult",
    "run_fastwam_once",
    "run_pi05_once",
    "run_smolvla_once",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    import importlib

    _native = importlib.import_module("._native", __name__)

    value = getattr(_native, name)
    globals()[name] = value
    return value
