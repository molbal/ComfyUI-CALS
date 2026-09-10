from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web

from cals.api import server as api_server
from cals.api.service import OpenAIService
from helpers import make_config
from test_api import FakeManager


def test_prompt_server_registration_and_workflow_preemption(tmp_path: Path) -> None:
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

    assert len(instance.handlers) == 1
    prompt = {"prompt": {"1": {"class_type": "KSampler"}}}
    assert instance.handlers[0](prompt) is prompt
    assert manager.unloaded
    assert instance.app.on_shutdown
