"""Python entrypoints for pi.cpp."""

__all__ = [
    "FastWamOfflineRunner",
    "FastWamResult",
    "Pi05OfflineRunner",
    "Pi05Result",
    "Pi05RunnerWrapper",
    "SmolVlaOfflineRunner",
    "SmolVlaResult",
    "build_pi05_runner",
    "run_fastwam_once",
    "run_smolvla_once",
]


def __getattr__(name: str):
    if name in {"Pi05RunnerWrapper", "build_pi05_runner"}:
        from pi_cpp.runner_wrapper import Pi05RunnerWrapper, build_pi05_runner

        globals()["Pi05RunnerWrapper"] = Pi05RunnerWrapper
        globals()["build_pi05_runner"] = build_pi05_runner
        return globals()[name]

    if name not in __all__:
        raise AttributeError(name)
    import importlib

    _native = importlib.import_module("._native", __name__)

    value = getattr(_native, name)
    globals()[name] = value
    return value
