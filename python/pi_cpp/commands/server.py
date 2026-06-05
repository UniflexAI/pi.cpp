"""WebSocket policy server command."""

from __future__ import annotations
from functools import partial
from pathlib import Path
from typing import Literal
from policy_websocket import WebsocketPolicyServer
import policy_websocket.websocket_server as websocket_server_module
from pi_cpp.server.fastwam_policy import FastWamPolicy
from pi_cpp.server.pi05_policy import Pi05Policy
from pi_cpp.server.qwenvla_policy import QwenVlaPolicy
from pi_cpp.server.smolvla_policy import SmolVlaPolicy

Model = Literal["pi05", "fastwam", "qwenvla", "smolvla"]
websocket_server_module._server.serve = partial(
    websocket_server_module._server.serve,
    ping_interval=None,
    ping_timeout=None,
)


def run_server(*, model: Model, model_dir: Path, host: str, port: int) -> int:
    if model == "pi05":
        policy = Pi05Policy(model_dir=model_dir)
    elif model == "fastwam":
        policy = FastWamPolicy(model_dir=model_dir)
    elif model == "qwenvla":
        policy = QwenVlaPolicy(model_dir=model_dir)
    elif model == "smolvla":
        policy = SmolVlaPolicy(model_dir=model_dir)
    else:
        raise ValueError(f"unsupported server model: {model}")

    server = WebsocketPolicyServer(
        policy=policy,
        host=host,
        port=port,
        metadata={
            "model": model,
            "model_dir": str(model_dir),
            "image_size": list(policy.image_size),
            "num_cameras": policy.num_cameras,
            "state_dim": policy.state_dim,
            "action_horizon": policy.action_horizon,
            "action_dim": policy.action_dim,
        },
    )
    server.serve_forever()
    return 0
