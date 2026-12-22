"""掌柜智库 — 管理员文档导入异步 MCP Server（默认端口 8003，对接 file_import_service :8000）。

设计要点：
1. 与只读查询 MCP Server（:8002）物理拆分，方便企业按角色做权限隔离（仅管理员或指定服务账号挂载）。
2. 采用「异步提交 + 状态轮询」契约：submit_document_import 仅向 :8000 提交上传并秒回 task_ids，
   绝不在 MCP 调用里同步阻塞等待 PDF 解析 / 切片 / 向量化完成。
3. 强制通过 httpx.AsyncClient（trust_env=False）对接 :8000，确保能共享其单进程内存任务状态表
   （utils/task_utils.py），同时避免被本机 HTTP_PROXY 劫持。
4. 内置文件类型白名单（.pdf / .md / .markdown）与路径存在性校验，防止 Agent 误传敏感文件。
5. 支持可选环境变量 MCP_IMPORT_API_KEY 进行 Bearer / X-API-Key 鉴权。
"""

import argparse
import hmac
import json
import mimetypes
import os
import sys
from contextlib import ExitStack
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

IMPORT_SERVICE_URL = os.getenv("IMPORT_SERVICE_URL", "http://127.0.0.1:8000").rstrip("/")
MCP_IMPORT_HOST = os.getenv("MCP_IMPORT_HOST", "127.0.0.1")
MCP_IMPORT_PORT = int(os.getenv("MCP_IMPORT_PORT", "8003"))
MCP_IMPORT_API_KEY = os.getenv("MCP_IMPORT_API_KEY", "").strip()
UPLOAD_TIMEOUT_SEC = float(os.getenv("MCP_UPLOAD_TIMEOUT_SEC", "60"))
STATUS_TIMEOUT_SEC = float(os.getenv("MCP_STATUS_TIMEOUT_SEC", "15"))
ALLOWED_EXTENSIONS = {".pdf", ".md", ".markdown"}


def _build_transport_security() -> Optional[TransportSecuritySettings]:
    """按配置放行局域网 Host；未显式配置且绑定 0.0.0.0 时关闭 DNS rebinding 拦截。"""
    allowed_raw = os.getenv("MCP_ALLOWED_HOSTS", "").strip()
    if allowed_raw:
        hosts = [h.strip() for h in allowed_raw.split(",") if h.strip()]
        return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts)
    if MCP_IMPORT_HOST in ("0.0.0.0", "::"):
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    return None


mcp = FastMCP(
    name="shopkeeper-kb-import",
    instructions=(
        "掌柜智库管理员文档导入异步 MCP 服务（会写入知识库向量库与对象存储，仅限授权管理员调用）。"
        "导入采用异步模式：先调用 submit_document_import 获取 task_ids，再用 get_import_task_status 轮询进度。"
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


@mcp.custom_route("/health", methods=["GET"])
async def mcp_health(request: Request) -> JSONResponse:
    """MCP 服务自身健康探测端点（不强制鉴权）。"""
    return JSONResponse({
        "ok": True,
        "service": "shopkeeper-kb-import-mcp",
        "backend": IMPORT_SERVICE_URL,
        "auth_enabled": bool(MCP_IMPORT_API_KEY),
    })


def _validate_file_paths(file_paths: list[str]) -> tuple[list[Path], Optional[str]]:
    if not file_paths:
        return [], "file_paths 不能为空"

    resolved: list[Path] = []
    for raw in file_paths:
        p = Path(str(raw or "").strip()).expanduser()
        if not str(raw or "").strip():
            return [], "file_paths 中包含空路径"
        if not p.exists() or not p.is_file():
            return [], f"文件不存在或不是普通文件: {raw}"
        if p.suffix.lower() not in ALLOWED_EXTENSIONS:
            return [], f"不支持的文件类型 '{p.suffix}'（仅支持 {sorted(ALLOWED_EXTENSIONS)}）: {p.name}"
        resolved.append(p.resolve())
    return resolved, None


@mcp.tool()
async def submit_document_import(file_paths: list[str]) -> dict[str, Any]:
    """异步提交一个或多个本地文档（PDF/MD）进入知识库导入流水线，提交后立即返回 task_ids。

    注意：该操作会真实修改知识库，请确认文件路径后再调用；调用完成后使用 get_import_task_status(task_id) 查询进度。

    Args:
        file_paths: 待导入的本地文档路径列表（仅允许 .pdf / .md / .markdown）。
    """
    paths, err = _validate_file_paths(file_paths)
    if err:
        return {"ok": False, "error": err}

    url = f"{IMPORT_SERVICE_URL}/upload"
    try:
        with ExitStack() as stack:
            multipart_files = []
            for p in paths:
                fh = stack.enter_context(p.open("rb"))
                mime_type = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                multipart_files.append(("files", (p.name, fh, mime_type)))

            async with httpx.AsyncClient(timeout=UPLOAD_TIMEOUT_SEC, trust_env=False) as client:
                resp = await client.post(url, files=multipart_files)

        if resp.status_code >= 400:
            return {"ok": False, "status_code": resp.status_code, "error": resp.text[:500]}

        data = resp.json()
        return {
            "ok": True,
            "code": data.get("code", 200),
            "message": data.get("message", ""),
            "task_ids": data.get("task_ids", []),
            "submitted_files": [p.name for p in paths],
        }
    except httpx.RequestError as exc:
        return {
            "ok": False,
            "error": f"无法连接导入服务 ({url}): {type(exc).__name__}: {exc}",
        }
    except ValueError as exc:
        return {"ok": False, "error": f"导入服务返回非 JSON 响应: {exc}"}


@mcp.tool()
async def get_import_task_status(task_id: str) -> dict[str, Any]:
    """查询单个文档导入任务的实时处理进度与状态。

    Args:
        task_id: 由 submit_document_import 返回的任务唯一标识。
    """
    tid = (task_id or "").strip()
    if not tid:
        return {"ok": False, "error": "task_id 不能为空"}

    url = f"{IMPORT_SERVICE_URL}/status/{tid}"
    try:
        async with httpx.AsyncClient(timeout=STATUS_TIMEOUT_SEC, trust_env=False) as client:
            resp = await client.get(url)

        if resp.status_code >= 400:
            return {"ok": False, "status_code": resp.status_code, "error": resp.text[:500]}

        data = resp.json()
        return {
            "ok": True,
            "task_id": data.get("task_id", tid),
            "status": data.get("status", ""),
            "done_list": data.get("done_list", []),
            "running_list": data.get("running_list", []),
        }
    except httpx.RequestError as exc:
        return {
            "ok": False,
            "error": f"无法连接导入服务 ({url}): {type(exc).__name__}: {exc}",
        }
    except ValueError as exc:
        return {"ok": False, "error": f"导入服务返回非 JSON 响应: {exc}"}


def create_asgi_app(transport: str = "streamable-http") -> Any:
    """构建带可选 API Key 鉴权的 ASGI 应用。"""
    if transport == "sse":
        app = mcp.sse_app()
    else:
        app = mcp.streamable_http_app()
    return _APIKeyAuthMiddleware(app, MCP_IMPORT_API_KEY)


def main() -> None:
    parser = argparse.ArgumentParser(description="Shopkeeper-Brain Admin Import MCP Server")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "sse", "stdio"],
        default="streamable-http",
        help="MCP 传输协议（默认 streamable-http）",
    )
    parser.add_argument("--host", default=MCP_IMPORT_HOST, help="HTTP 监听地址")
    parser.add_argument("--port", type=int, default=MCP_IMPORT_PORT, help="HTTP 监听端口")
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
        return

    app = create_asgi_app(args.transport)
    endpoint = "/sse" if args.transport == "sse" else "/mcp"
    auth_state = "enabled" if MCP_IMPORT_API_KEY else "disabled"
    print(
        json.dumps(
            {
                "service": "shopkeeper-kb-import-mcp",
                "transport": args.transport,
                "url": f"http://{args.host}:{args.port}{endpoint}",
                "health": f"http://{args.host}:{args.port}/health",
                "backend": IMPORT_SERVICE_URL,
                "auth": auth_state,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
