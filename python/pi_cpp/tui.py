"""Small first-impression dashboard for picpp runtime tasks."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Header, ListItem, ListView, RichLog, Static


HF_ASSET_REPO = "EddieWu577/picpp_assets"
PI_CPP_HOME = Path(os.environ.get("PI_CPP_HOME", Path.cwd()))
PICPP_ROOT = Path(os.environ.get("XDG_DATA_HOME", "~/.local/share/")).expanduser() / "picpp"
MODEL_ROOT = PICPP_ROOT / "models"
DATA_DIR = PICPP_ROOT / "data"
LIBERO_CONFIG = Path(os.environ.get("LIBERO_CONFIG_PATH", "/root/.libero"))
MODEL_ENV = {
    "pi05": ("PI_ONNX_DIR", "PI_ENGINE_DIR"),
    "fastwam": ("FASTWAM_ONNX_DIR", "FASTWAM_ENGINE_DIR"),
    "smolvla": ("SMOLVLA_ONNX_DIR", "SMOLVLA_ENGINE_DIR"),
    "qwenvla": ("QWENVLA_ONNX_DIR", "QWENVLA_ENGINE_DIR"),
}
DEFAULT_PROMPT = "Pick the akita black bowl from table center and place it on the plate"


class Model(NamedTuple):
    name: str
    info: tuple[str, ...]
    onnx: tuple[str, ...]
    engines: tuple[str, ...]


MODELS = (
    Model(
        "PI0.5",
        (
            "VL encoder: PaliGemma (Gemma 2B + SigLIP)",
            "action decoder: Gemma 300M flow matching head",
            "input: 2 LIBERO cameras, 200 prompt tokens",
            "action: 50-step chunk, execute first 10 actions",
        ),
        ("prefix_embed.onnx", "prefix_lm.onnx", "suffix_step.onnx"),
        ("prefix_embed.engine", "prefix_lm.engine", "suffix_step.engine"),
    ),
    Model(
        "FastWAM",
        (
            "VL encoder: T5 text cache + Wan2.2-5B video DiT",
            "action decoder: 1B action expert DiT",
            "input: 2 LIBERO cameras, precomputed T5 context len 128",
            "action: 32-step normalized chunk, 7-DoF output",
        ),
        ("vae_image_encoder.onnx", "video_prefill.onnx", "action_step_dynamic_kv.onnx"),
        ("vae_image_encoder.engine", "video_prefill.engine", "action_step_dynamic_kv.engine"),
    ),
    Model(
        "SmolVLA",
        (
            "VL encoder: SmolVLM2-500M-Video-Instruct",
            "action decoder: SmolVLA flow-matching expert",
            "input: 2 LIBERO cameras, 512px images, 48 prompt tokens",
            "action: 50-step normalized chunk, 7-DoF output",
        ),
        ("prefix_embed.onnx", "prefix_lm.onnx", "suffix_loop.onnx"),
        ("prefix_embed.engine", "prefix_lm.engine", "suffix_loop.engine"),
    ),
    Model(
        "QwenVLA",
        (
            "VL encoder: Qwen3-VL-4B-Instruct",
            "action decoder: DiT-B flow-matching expert",
            "input: 2 LIBERO cameras, precomputed Qwen prompt cache",
            "action: 10-step normalized chunk, 7-DoF output",
        ),
        ("backbone.onnx", "action_step.onnx"),
        ("backbone.engine", "action_step.engine"),
    ),
)


class PicppTui(App[None]):
    CSS = """
    Screen { layout: vertical; }
    #main { height: 1fr; }
    #left { width: 1fr; }
    #right { width: 3fr; }
    #models { height: 1fr; border: round $primary; }
    #results { height: 1fr; border: round $secondary; padding: 0 1; }
    #info { height: 1fr; border: round $accent; padding: 0 1; }
    #assets { height: 1fr; border: round $secondary; }
    #log { height: 1fr; border: round $secondary; }
    #keys { height: 1; padding: 0 1; background: $panel; }
    """
    BINDINGS = [
        Binding("up", "previous_model", show=False, priority=True),
        Binding("down", "next_model", show=False, priority=True),
        Binding("q", "quit", show=False),
        Binding("d", "download", show=False),
        Binding("b", "build", show=False),
        Binding("l", "latency", show=False),
        Binding("e", "eval", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.model_index = 0
        self.model = MODELS[0]
        self.runtime = ""
        self.model_dir = MODEL_ROOT
        self.make = ""
        self.prompt = ""
        self.process: subprocess.Popen[str] | None = None
        self.command_kind = ""
        self.result: dict[str, object] = {}
        self.json_lines: list[str] = []
        self.select_model(0)

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield ListView(
                    *[ListItem(Static(model.name)) for model in MODELS],
                    id="models",
                )
                yield Static(id="results")
            with Vertical(id="right"):
                yield Static(id="info")
                yield DataTable(id="assets")
                yield RichLog(id="log", max_lines=1000, wrap=False, highlight=False, auto_scroll=True)
        yield Static(
            Text.assemble(
                ("up/down", "bold cyan"),
                " model | ",
                ("d", "bold green"),
                " Download ONNX | ",
                ("b", "bold yellow"),
                " Build engine | ",
                ("l", "bold magenta"),
                " Latency | ",
                ("e", "bold blue"),
                " Eval | ",
                ("q", "bold red"),
                " Quit",
            ),
            id="keys",
        )

    def on_mount(self) -> None:
        self.title = "picpp TUI"
        self.query_one("#models", ListView).border_title = "Models"
        self.query_one("#results", Static).border_title = "Results"
        self.query_one("#info", Static).border_title = "Info"
        self.query_one("#assets", DataTable).border_title = "Assets"
        self.query_one("#log", RichLog).border_title = "run log"
        self.query_one("#models", ListView).index = 0
        self.query_one("#models", ListView).focus()
        self.query_one("#assets", DataTable).cursor_type = "row"
        self.write_log(f"picpp TUI ready. data root: {PICPP_ROOT}")
        self.refresh_screen()

    def on_unmount(self) -> None:
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        self.select_model(event.list_view.index or 0)
        self.refresh_screen()

    def action_previous_model(self) -> None:
        self.select_model((self.model_index - 1) % len(MODELS))
        self.query_one("#models", ListView).index = self.model_index
        self.refresh_screen()

    def action_next_model(self) -> None:
        self.select_model((self.model_index + 1) % len(MODELS))
        self.query_one("#models", ListView).index = self.model_index
        self.refresh_screen()

    def select_model(self, index: int) -> None:
        self.model_index = index
        self.model = MODELS[index]
        if self.model.name == "PI0.5":
            self.runtime = "pi05"
            self.model_dir = MODEL_ROOT / "pi05-libero"
            self.make = "engines_pi05"
            self.prompt = DEFAULT_PROMPT
        elif self.model.name == "FastWAM":
            self.runtime = "fastwam"
            self.model_dir = MODEL_ROOT / "fastwam_libero"
            self.make = "engines_fastwam"
            self.prompt = "put the bowl on the plate"
        elif self.model.name == "SmolVLA":
            self.runtime = "smolvla"
            self.model_dir = MODEL_ROOT / "smolvla_libero"
            self.make = "engines_smolvla"
            self.prompt = DEFAULT_PROMPT
        else:
            self.runtime = "qwenvla"
            self.model_dir = MODEL_ROOT / "qwenvla_libero"
            self.make = "engines_qwenvla"
            self.prompt = DEFAULT_PROMPT
        self.result = {}

    def refresh_screen(self) -> None:
        body = Text()
        body.append(f"{self.model.name}\n", style="bold cyan")
        body.append(f"assets: {self.model_dir}\n")
        body.append(f"HF: {HF_ASSET_REPO}\n\n", style="dim")
        for line in self.model.info:
            body.append(f"{line}\n")
        self.query_one("#info", Static).update(body)

        assets = self.query_one("#assets", DataTable)
        assets.clear(columns=True)
        assets.add_columns("group", "item", "status")
        for name in self.model.onnx:
            path = self.model_dir / "onnx" / str(name)
            assets.add_row("onnx", str(name), "[green]present[/]" if path.exists() else "[red]missing[/]")
        for name in self.model.engines:
            path = self.model_dir / "engines" / str(name)
            assets.add_row("engine", str(name), "[green]present[/]" if path.exists() else "[red]missing[/]")
        env_ready = (LIBERO_CONFIG / "config.yaml").exists()
        assets.add_row("env", "libero / lerobot", "[green]present[/]" if env_ready else "[red]missing[/]")

        result = Text()
        result.append(f"model: {self.model.name}\n")
        result.append(f"status: {self.result.get('status', 'idle')}\n\n")
        if self.result.get("command") == "latency":
            for key, value in self.result.items():
                if key.endswith("_ms") and key not in {"preprocess_ms", "postprocess_ms"}:
                    result.append(f"{key}: {float(value):.3f} ms\n")
        elif self.result.get("command") == "eval" or {"mse", "l1"}.issubset(self.result):
            result.append(f"samples: {int(self.result.get('samples', 0))}\n")
            result.append(f"mse: {float(self.result.get('mse', 0.0)):.6f}\n")
            result.append(f"l1: {float(self.result.get('l1', 0.0)):.6f}\n")
        else:
            result.append("latency: -\n")
            result.append("eval mse: -\n")
            result.append("eval l1: -\n")
        summary_path = DATA_DIR / "libero" / f"{self.runtime}_400_summary.json"
        result.append("\nLIBERO 400 episodes\n", style="bold cyan")
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            result.append(
                f"overall: {int(summary['successes'])}/{int(summary['episodes'])} "
                f"({float(summary['success_rate']) * 100.0:.1f}%)\n",
                style="green",
            )
            for suite in summary["suites"]:
                result.append(
                    f"{suite['suite']}: {int(suite['successes'])}/{int(suite['episodes'])} "
                    f"({float(suite['success_rate']) * 100.0:.1f}%)\n"
                )
        else:
            result.append("-\n")
        self.query_one("#results", Static).update(result)

    def action_download(self) -> None:
        command = [
            "hf",
            "download",
            HF_ASSET_REPO,
            "--repo-type",
            "dataset",
            "--include",
            f"{self.model_dir.name}/**",
            "--local-dir",
            str(MODEL_ROOT),
        ]
        self.run_command(command, "download")

    def action_build(self) -> None:
        env = os.environ.copy()
        env["PI_CPP_DATA_DIR"] = str(DATA_DIR)
        env["LIBERO_CONFIG_PATH"] = str(LIBERO_CONFIG)
        env["PYTHONPATH"] = f"{PI_CPP_HOME / 'python'}" + (
            f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
        )
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LIBERO_CONFIG.mkdir(parents=True, exist_ok=True)
        onnx_key, engine_key = MODEL_ENV[self.runtime]
        env[onnx_key] = str(self.model_dir / "onnx")
        env[engine_key] = str(self.model_dir / "engines")
        self.run_command(["make", self.make], "build", env=env)

    def action_latency(self) -> None:
        self.run_command(
            [
                "picpp",
                "latency",
                "--model",
                self.runtime,
                "--model-dir",
                str(self.model_dir),
                "--prompt",
                self.prompt,
            ],
            "latency",
        )

    def action_eval(self) -> None:
        env = os.environ.copy()
        env["PI_CPP_DATA_DIR"] = str(DATA_DIR)
        env["LIBERO_CONFIG_PATH"] = str(LIBERO_CONFIG)
        env["PICPP_EVAL_PROGRESS"] = "1"
        env["PYTHONPATH"] = f"{PI_CPP_HOME / 'python'}" + (
            f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
        )
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LIBERO_CONFIG.mkdir(parents=True, exist_ok=True)
        eval_command = [
            "picpp",
            "eval",
            "--model",
            self.runtime,
            "--dataset",
            "lerobot/libero",
            "--model-dir",
            str(self.model_dir),
        ]
        self.run_command(
            [
                "sh",
                "-lc",
                "uv sync --frozen --no-dev --extra lerobot --extra libero && "
                + shlex.join(eval_command),
            ],
            "eval",
            env=env,
        )

    def run_command(self, command: list[str], kind: str, env: dict[str, str] | None = None) -> None:
        if self.process and self.process.poll() is None:
            self.write_log(f"process still running: pid {self.process.pid}")
            return
        self.command_kind = kind
        self.result = {"status": f"running {kind}"}
        self.json_lines = []
        self.refresh_screen()
        self.run_worker(lambda: self.run_subprocess(command, env or os.environ.copy()), thread=True, exclusive=True)

    def run_subprocess(self, command: list[str], env: dict[str, str]) -> None:
        self.call_from_thread(self.write_log, "$ " + " ".join(shlex.quote(part) for part in command))
        self.process = subprocess.Popen(
            command,
            cwd=PI_CPP_HOME,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            start_new_session=True,
        )
        for line in self.process.stdout:
            stripped = line.rstrip()
            if self.command_kind in {"latency", "eval"} and (self.json_lines or stripped.startswith("{")):
                self.json_lines.append(stripped)
                if stripped == "}":
                    data = json.loads("\n".join(self.json_lines))
                    self.json_lines = []
                    self.call_from_thread(lambda data=data: self.result.update(data))
                    self.call_from_thread(self.refresh_screen)
                continue
            self.call_from_thread(self.write_log, stripped)
        return_code = self.process.wait()
        self.call_from_thread(self.write_log, f"[exit {return_code}]")
        self.result["status"] = "completed" if return_code == 0 else f"failed ({return_code})"
        self.process = None
        self.call_from_thread(self.refresh_screen)

    def write_log(self, line: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.query_one("#log", RichLog).write(f"[{timestamp}] {line}", scroll_end=True)


def main() -> int:
    PicppTui().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
