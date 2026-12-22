"""掌柜智库 — 只读查询异步 MCP Server（默认端口 8002，对接 query_service :8001）。

设计要点：
1. 与后端 query_service 通过 httpx.AsyncClient 异步 HTTP 解耦，不重复加载 BGE-M3 / Reranker 显存，
   并规避 node_web_search_mcp 内部 asyncio.run() 在协程中的事件循环冲突。
2. 默认使用无状态 Streamable HTTP（/mcp），方便多端 Agent / IDE 工具（Cursor、Claude Code、DeepAgent）
   稳定接入，服务端重启后不会出现旧 Mcp-Session-Id 失效。
3. 强制 trust_env=False，避免访问 localhost/内网服务时被终端注入的 HTTP_PROXY 劫持。
4. 支持可选环境变量 MCP_QUERY_API_KEY 进行 Bearer / X-API-Key 鉴权；未配置时放行便于本地联调。
"""

import argparse
import hmac
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import httpx
import uvicorn
from dotenv import find_dotenv, load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse

load_dotenv(find_dotenv())

QUERY_SERVICE_URL = os.getenv("QUERY_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/")
MCP_QUERY_HOST = os.getenv("MCP_QUERY_HOST", "127.0.0.1")
MCP_QUERY_PORT = int(os.getenv("MCP_QUERY_PORT", "8002"))
MCP_QUERY_API_KEY = os.getenv("MCP_QUERY_API_KEY", "").strip()
QUERY_TIMEOUT_SEC = float(os.getenv("MCP_QUERY_TIMEOUT_SEC", "180"))
SHORT_TIMEOUT_SEC = float(os.getenv("MCP_SHORT_TIMEOUT_SEC", "30"))


def _build_transport_security() -> Optional[TransportSecuritySettings]:
    """按配置放行局域网 Host；未显式配置且绑定 0.0.0.0 时关闭 DNS rebinding 拦截。"""
    allowed_raw = os.getenv("MCP_ALLOWED_HOSTS", "").strip()
    if allowed_raw:
        hosts = [h.strip() for h in allowed_raw.split(",") if h.strip()]
        return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts)
    if MCP_QUERY_HOST in ("0.0.0.0", "::"):
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    return None


mcp = FastMCP(
    name="shopkeeper-kb-query",
    instructions=(
        "掌柜智库只读问答 MCP 服务。提供基于本地父子索引 + BGE-M3 混合检索 + BGE-Reranker "
        "（含置信度熔断拒答）与微调小模型总结的产品说明书问答、会话历史查询与清理能力。"
        "本服务不会修改或写入知识库内容。"
    ),
    stateless_http=True,
    streamable_http_path="/mcp",
    transport_security=_build_transport_security(),
)


class _APIKeyAuthMiddleware:
    """纯 ASGI 鉴权中间件（兼容 Streamable HTTP / SSE，不缓冲流式响应）。"""

    def __init__(self, app: Any, api_key: str) -> None:
        self.app = app
        self.api_key = api_key

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if not self.api_key or scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "")
        if path == "/health" or method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        auth_header = headers.get("authorization", "")
        token = ""
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        if not token:
            token = headers.get("x-api-key", "").strip()

        if not token or not hmac.compare_digest(token, self.api_key):
            resp = JSONResponse({"error": "Unauthorized: invalid or missing API key"}, status_code=401)
            await resp(scope, receive, send)
            return

        await self.app(scope, receive, send)


async def _request_query_service(
    method: str,
    path: str,
    *,
    timeout: float = SHORT_TIMEOUT_SEC,
    json_body: Optional[dict[str, Any]] = None,
    params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    url = f"{QUERY_SERVICE_URL}{path}"
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            resp = await client.request(method, url, json=json_body, params=params)
        if resp.status_code >= 400:
            return {
                "ok": False,
                "status_code": resp.status_code,
                "error": resp.text[:500],
            }
        data = resp.json()
        if isinstance(data, dict):
            return {"ok": True, **data}
        return {"ok": True, "data": data}
    except httpx.RequestError as exc:
        return {
            "ok": False,
            "error": f"无法连接查询服务 ({url}): {type(exc).__name__}: {exc}",
        }
    except ValueError as exc:
        return {
            "ok": False,
            "error": f"查询服务返回非 JSON 响应: {exc}",
        }


@mcp.custom_route("/health", methods=["GET"])
async def mcp_health(request: Request) -> JSONResponse:
    """MCP 服务自身健康探测端点（不强制鉴权）。"""
    return JSONResponse({
        "ok": True,
        "service": "shopkeeper-kb-query-mcp",
        "backend": QUERY_SERVICE_URL,
        "auth_enabled": bool(MCP_QUERY_API_KEY),
    })


@mcp.tool()
async def ask_knowledge_base(
    query: str,
    session_id: Optional[str] = None,
    web_search_enabled: Optional[bool] = None,
) -> dict[str, Any]:
    """向掌柜智库发起智能问答（非流式，返回经校验与清洗的成品答案）。

    Args:
        query: 用户问题（必填，非空）。
        session_id: 会话唯一标识；传入相同值可启用多轮上下文指代消解，不传则自动新建会话。
        web_search_enabled: 是否开启联网搜索兜底；不传（None）时沿用后端 .env 中的 WEB_SEARCH_ENABLED。
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {"ok": False, "error": "query 不能为空"}

    payload: dict[str, Any] = {
        "query": cleaned_query,
        "is_stream": False,
    }
    if session_id and session_id.strip():
        payload["session_id"] = session_id.strip()
    if isinstance(web_search_enabled, bool):
        payload["web_search_enabled"] = web_search_enabled

    result = await _request_query_service(
        "POST",
        "/query",
        timeout=QUERY_TIMEOUT_SEC,
        json_body=payload,
    )
    if not result.get("ok"):
        return result

    # 兼容 query_service 非流式返回的单数键 image_url，对外统一输出 image_urls
    image_urls = result.get("image_urls")
    if image_urls is None:
        image_urls = result.get("image_url") or []
    return {
        "ok": True,
        "session_id": result.get("session_id", session_id or ""),
        "answer": result.get("answer", ""),
        "done_list": result.get("done_list", []),
        "image_urls": image_urls,
        "sources": result.get("sources", []),
        "message": result.get("message", ""),
    }


@mcp.tool()
async def get_chat_history(session_id: str, limit: int = 20) -> dict[str, Any]:
    """查询指定会话的历史对话记录。

    Args:
        session_id: 会话唯一标识（必填）。
        limit: 返回的最近消息条数，范围 1~100，默认 20。
    """
    sid = (session_id or "").strip()
    if not sid:
        return {"ok": False, "error": "session_id 不能为空"}
    safe_limit = max(1, min(int(limit), 100))
    return await _request_query_service("GET", f"/history/{sid}", params={"limit": safe_limit})


@mcp.tool()
async def clear_chat_history(session_id: str) -> dict[str, Any]:
    """清空指定会话的对话缓存（知识库零写入，仅影响该 session_id 的聊天记录）。

    Args:
        session_id: 要清空的会话唯一标识（必填）。
    """
    sid = (session_id or "").strip()
    if not sid:
        return {"ok": False, "error": "session_id 不能为空"}
    return await _request_query_service("DELETE", f"/history/{sid}")


@mcp.tool()
async def check_query_service_health() -> dict[str, Any]:
    """检查后端智能问答查询服务（:8001）是否在线可用。"""
    return await _request_query_service("GET", "/health", timeout=10.0)


def create_asgi_app(transport: str = "streamable-http") -> Any:
    """构建带可选 API Key 鉴权的 ASGI 应用。"""
    if transport == "sse":
        app = mcp.sse_app()
    else:
        app = mcp.streamable_http_app()
    return _APIKeyAuthMiddleware(app, MCP_QUERY_API_KEY)


def main() -> None:
    parser = argparse.ArgumentParser(description="Shopkeeper-Brain Read-Only Query MCP Server")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "sse", "stdio"],
        default="streamable-http",
        help="MCP 传输协议（默认 streamable-http）",
    )
    parser.add_argument("--host", default=MCP_QUERY_HOST, help="HTTP 监听地址")
    parser.add_argument("--port", type=int, default=MCP_QUERY_PORT, help="HTTP 监听端口")
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
        return

    app = create_asgi_app(args.transport)
    endpoint = "/sse" if args.transport == "sse" else "/mcp"
    auth_state = "enabled" if MCP_QUERY_API_KEY else "disabled"
    print(
        json.dumps(
            {
                "service": "shopkeeper-kb-query-mcp",
                "transport": args.transport,
                "url": f"http://{args.host}:{args.port}{endpoint}",
                "health": f"http://{args.host}:{args.port}/health",
                "backend": QUERY_SERVICE_URL,
                "auth": auth_state,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
