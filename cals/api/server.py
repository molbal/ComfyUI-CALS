from __future__ import annotations

import asyncio
import atexit
import logging
from typing import Any

from aiohttp import web

from ..config import CalsConfig, load_config, resolve_model_paths
from ..lifecycle import RuntimeManager
from ..runtime import validate_llama_cpp_install
from .routes import register_openai_routes
from .service import OpenAIService


logger = logging.getLogger("cals.api.server")

_REGISTERED = False
_SERVICE: OpenAIService | None = None


def _build_service(prompt_server: Any) -> tuple[OpenAIService, str]:
    config: CalsConfig | None = None
    paths = None
    try:
        config = load_config()
        paths = resolve_model_paths(config)
        validate_llama_cpp_install(config)
        manager = RuntimeManager(
            config,
            paths,
            busy_check=lambda: prompt_server.prompt_queue.get_tasks_remaining() > 0,
        )
        return OpenAIService(config, paths, manager), config.server.prefix
    except Exception as error:
        logger.error("CALS startup validation failed: %s", error)
        prefix = config.server.prefix if config is not None else "/cals"
        return OpenAIService(config, paths, None, startup_error=error), prefix


def get_service() -> OpenAIService | None:
    return _SERVICE


def _preempt_prompt(json_data: dict[str, Any]) -> dict[str, Any]:
    if _SERVICE is not None:
        try:
            _SERVICE.preempt_for_workflow()
        except Exception:
            logger.exception("CALS failed to unload before workflow submission.")
            raise
    return json_data


async def _shutdown(app: web.Application) -> None:
    if _SERVICE is not None:
        await asyncio.to_thread(_SERVICE.unload)


def _atexit_shutdown() -> None:
    if _SERVICE is not None:
        try:
            _SERVICE.unload()
        except Exception:
            logger.exception("Failed to unload CALS during interpreter shutdown.")


def init_openai_endpoints(
    service: OpenAIService | None = None,
    force_reregister: bool = False,
) -> bool:
    global _REGISTERED, _SERVICE
    if _REGISTERED and not force_reregister:
        return True

    try:
        from server import PromptServer
    except ImportError:
        logger.info("ComfyUI PromptServer is unavailable; CALS routes were not registered.")
        return False
    prompt_server = getattr(PromptServer, "instance", None)
    if prompt_server is None:
        logger.info("PromptServer.instance is not initialized; CALS routes were not registered.")
        return False

    if service is None:
        service, prefix = _build_service(prompt_server)
    else:
        prefix = service.config.server.prefix if service.config is not None else "/cals"
    _SERVICE = service

    register_openai_routes(prompt_server.routes, service, prefix)
    prompt_server.add_on_prompt_handler(_preempt_prompt)
    prompt_server.app.on_shutdown.append(_shutdown)
    atexit.register(_atexit_shutdown)
    _REGISTERED = True

    if service.healthy:
        logger.info("CALS OpenAI API registered at %s with default model %s.", prefix, service.config.server.default_model)
    else:
        logger.error("CALS API registered at %s in unhealthy state: %s", prefix, service.startup_error)
    return True
