from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from typing import Any, AsyncIterator

from aiohttp import web

from ..errors import CalsUnavailableError
from .protocol import create_error_response, parse_chat_request, parse_completion_request
from .service import OpenAIService


logger = logging.getLogger("cals.api.routes")


def _cors_headers() -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, Origin, User-Agent, X-Requested-With",
        "Access-Control-Max-Age": "86400",
    }


def _json_response(data: Any, status: int = 200) -> web.Response:
    return web.json_response(
        data,
        status=status,
        headers=_cors_headers(),
        dumps=lambda value: json.dumps(value, ensure_ascii=False),
    )


def _error_response(error: Exception) -> web.Response:
    if isinstance(error, KeyError):
        return _json_response(
            create_error_response(str(error.args[0]), code="model_not_found"),
            status=404,
        )
    if isinstance(error, (ValueError, TypeError)):
        return _json_response(create_error_response(str(error)), status=400)
    if isinstance(error, CalsUnavailableError):
        logger.error("CALS service unavailable: %s", error)
        return _json_response(
            create_error_response(str(error), error_type="server_error", code="service_unavailable"),
            status=503,
        )
    logger.exception("CALS request failed: %s", error)
    return _json_response(
        create_error_response(str(error), error_type="server_error", code="generation_error"),
        status=500,
    )


class OpenAIRoutes:
    def __init__(self, service: OpenAIService) -> None:
        self.service = service

    async def options_handler(self, request: web.Request) -> web.Response:
        return web.Response(status=204, headers=_cors_headers())

    async def health_handler(self, request: web.Request) -> web.Response:
        started = time.monotonic()
        health = self.service.health()
        self.service.metrics.observe_request(
            endpoint="health",
            model="-",
            status=health["status"],
            duration_seconds=time.monotonic() - started,
        )
        if health["status"] != "ok":
            logger.error("CALS health check failed: %s", health.get("error", "unknown error"))
        return _json_response(health, status=200 if health["status"] == "ok" else 503)

    async def metrics_handler(self, request: web.Request) -> web.Response:
        body = self.service.render_metrics()
        return web.Response(
            text=body,
            headers={
                "Content-Type": "text/plain; version=0.0.4; charset=utf-8",
                **_cors_headers(),
            },
        )

    async def models_handler(self, request: web.Request) -> web.Response:
        try:
            return _json_response({"object": "list", "data": self.service.list_models()})
        except Exception as error:
            return _error_response(error)

    async def model_retrieve_handler(self, request: web.Request) -> web.Response:
        try:
            return _json_response(self.service.retrieve_model(request.match_info["model_id"]))
        except Exception as error:
            return _error_response(error)

    async def free_handler(self, request: web.Request) -> web.Response:
        try:
            unloaded = await asyncio.to_thread(self.service.unload)
            return _json_response({"status": "ok", "unloaded": unloaded})
        except Exception as error:
            return _error_response(error)

    async def _body(self, request: web.Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Invalid JSON request body.") from error
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        return body

    async def _sse(
        self,
        request: web.Request,
        chunks: AsyncIterator[dict[str, Any]],
    ) -> web.StreamResponse:
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                **_cors_headers(),
            },
        )
        await response.prepare(request)
        try:
            async with contextlib.aclosing(chunks):
                async for chunk in chunks:
                    payload = json.dumps(chunk, ensure_ascii=False)
                    await response.write(f"data: {payload}\n\n".encode("utf-8"))
        except asyncio.CancelledError:
            raise
        except ConnectionResetError:
            logger.info("CALS SSE client disconnected.")
            return response
        except Exception as error:
            if request.transport is None or request.transport.is_closing():
                logger.info("CALS SSE client disconnected.")
                return response
            logger.exception("CALS SSE stream failed: %s", error)
            payload = json.dumps(
                create_error_response(str(error), error_type="server_error", code="stream_error"),
                ensure_ascii=False,
            )
            await response.write(f"data: {payload}\n\n".encode("utf-8"))
        try:
            await response.write(b"data: [DONE]\n\n")
        except ConnectionResetError:
            logger.info("CALS SSE client disconnected before [DONE].")
        return response

    async def chat_completions_handler(self, request: web.Request) -> web.StreamResponse:
        queue_ticket = None
        alias = "-"
        endpoint = "chat_completions"
        started = time.monotonic()
        try:
            parsed = parse_chat_request(await self._body(request))
            self.service.require_ready()
            alias = self.service.resolve_alias(parsed.model)
            self.service.preflight_alias(alias, parsed.tools, parsed.sampling)
            queue_ticket = self.service.reserve_generation(alias)
            if parsed.stream:
                response = await self._sse(request, self.service.stream_chat_completion(parsed, queue_ticket))
            else:
                response = _json_response(
                    await asyncio.to_thread(self.service.run_chat_completion, parsed, queue_ticket)
                )
            self.service.metrics.observe_request(
                endpoint=endpoint,
                model=alias,
                status="ok" if response.status == 200 else "error",
                duration_seconds=time.monotonic() - started,
            )
            return response
        except Exception as error:
            self.service.cancel_reservation(queue_ticket)
            self.service.metrics.observe_request(
                endpoint=endpoint,
                model=alias,
                status="error",
                duration_seconds=time.monotonic() - started,
            )
            self.service.metrics.observe_failure(endpoint=endpoint, model=alias, error_type=type(error).__name__)
            return _error_response(error)

    async def completions_handler(self, request: web.Request) -> web.StreamResponse:
        queue_ticket = None
        alias = "-"
        endpoint = "completions"
        started = time.monotonic()
        try:
            parsed = parse_completion_request(await self._body(request))
            self.service.require_ready()
            alias = self.service.resolve_alias(parsed.model)
            self.service.preflight_alias(alias, sampling=parsed.sampling, for_completions=True)
            queue_ticket = self.service.reserve_generation(alias)
            if parsed.stream:
                response = await self._sse(request, self.service.stream_text_completion(parsed, queue_ticket))
            else:
                response = _json_response(
                    await asyncio.to_thread(self.service.run_text_completion, parsed, queue_ticket)
                )
            self.service.metrics.observe_request(
                endpoint=endpoint,
                model=alias,
                status="ok" if response.status == 200 else "error",
                duration_seconds=time.monotonic() - started,
            )
            return response
        except Exception as error:
            self.service.cancel_reservation(queue_ticket)
            self.service.metrics.observe_request(
                endpoint=endpoint,
                model=alias,
                status="error",
                duration_seconds=time.monotonic() - started,
            )
            self.service.metrics.observe_failure(endpoint=endpoint, model=alias, error_type=type(error).__name__)
            return _error_response(error)


def register_openai_routes(
    target: web.RouteTableDef | web.Application,
    service: OpenAIService,
    prefix: str = "/cals",
) -> None:
    handler = OpenAIRoutes(service)
    endpoints: list[tuple[str, str, Any]] = [
        ("GET", f"{prefix}/health", handler.health_handler),
        ("GET", f"{prefix}/v1/health", handler.health_handler),
        ("GET", f"{prefix}/metrics", handler.metrics_handler),
        ("GET", f"{prefix}/v1/metrics", handler.metrics_handler),
        ("GET", f"{prefix}/models", handler.models_handler),
        ("GET", f"{prefix}/v1/models", handler.models_handler),
        ("GET", f"{prefix}/models/{{model_id}}", handler.model_retrieve_handler),
        ("GET", f"{prefix}/v1/models/{{model_id}}", handler.model_retrieve_handler),
        ("POST", f"{prefix}/models/free", handler.free_handler),
        ("POST", f"{prefix}/v1/models/free", handler.free_handler),
        ("POST", f"{prefix}/chat/completions", handler.chat_completions_handler),
        ("POST", f"{prefix}/v1/chat/completions", handler.chat_completions_handler),
        ("POST", f"{prefix}/completions", handler.completions_handler),
        ("POST", f"{prefix}/v1/completions", handler.completions_handler),
    ]
    for _, path, _ in list(endpoints):
        endpoints.append(("OPTIONS", path, handler.options_handler))

    if isinstance(target, web.RouteTableDef):
        for method, path, callback in endpoints:
            target.route(method, path)(callback)
    else:
        for method, path, callback in endpoints:
            target.router.add_route(method, path, callback)


def create_openai_app(service: OpenAIService, prefix: str = "/cals") -> web.Application:
    app = web.Application()
    register_openai_routes(app, service, prefix)
    return app
