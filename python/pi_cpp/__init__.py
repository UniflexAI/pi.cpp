"""Python entrypoints for pi.cpp."""

__all__ = [
    "FastWamOfflineRunner",
    "FastWamResult",
    "FastWamRunnerWrapper",
    "Pi05OfflineRunner",
    "Pi05Result",
    "Pi05RunnerWrapper",
    "QwenVlaOfflineRunner",
    "QwenVlaResult",
    "QwenVlaRunnerWrapper",
    "SmolVlaOfflineRunner",
    "SmolVlaResult",
    "SmolVlaRunnerWrapper",
    "build_fastwam_runner",
    "build_pi05_runner",
    "build_qwenvla_runner",
    "build_smolvla_runner",
]


def __getattr__(name: str):
    if name in {
        "FastWamRunnerWrapper",
        "Pi05RunnerWrapper",
        "QwenVlaRunnerWrapper",
        "SmolVlaRunnerWrapper",
        "build_fastwam_runner",
        "build_pi05_runner",
        "build_qwenvla_runner",
        "build_smolvla_runner",
    }:
        from pi_cpp.runner_wrapper import (
            FastWamRunnerWrapper,
            Pi05RunnerWrapper,
            QwenVlaRunnerWrapper,
            SmolVlaRunnerWrapper,
            build_fastwam_runner,
            build_pi05_runner,
            build_qwenvla_runner,
            build_smolvla_runner,
        )

        globals()["FastWamRunnerWrapper"] = FastWamRunnerWrapper
        globals()["Pi05RunnerWrapper"] = Pi05RunnerWrapper
        globals()["QwenVlaRunnerWrapper"] = QwenVlaRunnerWrapper
        globals()["SmolVlaRunnerWrapper"] = SmolVlaRunnerWrapper
        globals()["build_fastwam_runner"] = build_fastwam_runner
        globals()["build_pi05_runner"] = build_pi05_runner
        globals()["build_qwenvla_runner"] = build_qwenvla_runner
        globals()["build_smolvla_runner"] = build_smolvla_runner
        return globals()[name]

    if name not in __all__:
        raise AttributeError(name)
    import importlib

    _native = importlib.import_module("._native", __name__)

    value = getattr(_native, name)
    globals()[name] = value
    return value
