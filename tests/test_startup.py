from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web

from cals.api import server as api_server
from cals.api.service import OpenAIService
from cals.errors import CalsDependencyError
from helpers import make_config
from test_api import FakeManager


def test_prompt_server_registration_uses_queue_coordinator(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path)
    manager = FakeManager()
    service = OpenAIService(config, paths, manager)

    class FakePromptServer:
        instance = None

    instance = SimpleNamespace(
        routes=web.RouteTableDef(),
        app=web.Application(),
        handlers=[],
    )

    def add_on_prompt_handler(handler):
        instance.handlers.append(handler)

    instance.add_on_prompt_handler = add_on_prompt_handler
    FakePromptServer.instance = instance

    with patch.dict(sys.modules, {"server": SimpleNamespace(PromptServer=FakePromptServer)}):
        api_server._REGISTERED = False
        assert api_server.init_openai_endpoints(service=service) is True

    assert instance.handlers == []
    assert not manager.unloaded
    assert instance.app.on_shutdown


def test_startup_keeps_routes_unhealthy_when_executable_validation_fails(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path)
    prompt_server = SimpleNamespace(prompt_queue=object())

    with (
        patch.object(api_server, "load_config", return_value=config),
        patch.object(api_server, "resolve_model_paths", return_value=paths),
        patch.object(
            api_server,
            "validate_llama_server_install",
            side_effect=CalsDependencyError("CALS llama-server executable does not exist or is not executable: missing.exe."),
        ),
    ):
        service, prefix = api_server._build_service(prompt_server)

    assert prefix == "/cals"
    assert not service.healthy
    assert "does not exist or is not executable" in str(service.startup_error)
