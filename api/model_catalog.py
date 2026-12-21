"""Publish configured worker model names and intersect them on the master."""

import asyncio
import json
import os
from pathlib import Path
import re

import aiohttp
from aiohttp import web
import folder_paths
import server

from ..utils.config import load_config
from ..utils.network import build_worker_url, get_client_session


CATALOG_FILE = Path(__file__).parent.parent / "model_catalog.json"
WORKER_ROUTE = "/distributed/worker_model_catalog"
NO_CACHE = {"Cache-Control": "no-store"}


def _valid_key(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value)


def _valid_name(name):
    # Forward slashes are portable across worker platforms. Reject drive names,
    # absolute paths, hidden files, empty components and relative navigation.
    return (
        isinstance(name, str)
        and name.isprintable()
        and "\\" not in name
        and ":" not in name
        and all(part and not part.startswith(".") for part in name.split("/"))
    )


def _category_files(category, options):
    if not _valid_key(category) or not isinstance(options, dict):
        raise ValueError("Invalid category")
    if options.keys() - {"folder", "extensions", "include"}:
        raise ValueError("Unknown model catalog option")
    folder = options.get("folder", category)
    if not _valid_key(folder) or folder in {"custom_nodes", "datasets", "input", "output", "temp", "user"}:
        raise ValueError("Invalid model folder")

    # Use ComfyUI's registered roots (including extra_model_paths.yaml) and
    # defaults. Other folders must be single directories under models/.
    roots, defaults = folder_paths.folder_names_and_paths.get(
        folder, ([Path(folder_paths.models_dir) / folder], set())
    )
    extensions = options.get("extensions", list(defaults or ()))
    if not isinstance(extensions, list) or not extensions or not all(
        isinstance(ext, str) and re.fullmatch(r"\.[a-zA-Z0-9_-]+", ext) for ext in extensions
    ):
        raise ValueError("Expected file extensions")
    extensions = {ext.lower() for ext in extensions}
    include = None
    if "include" in options:
        if not isinstance(options["include"], list) or not all(map(_valid_name, options["include"])):
            raise ValueError("Expected relative model names")
        include = set(options["include"])

    files_by_name = {}
    for root in map(Path, roots):
        if root.is_symlink():
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                path = Path(directory) / filename
                if path.suffix.lower() not in extensions:
                    continue
                name = path.relative_to(root).as_posix()
                if not _valid_name(name) or (include is not None and name not in include):
                    continue
                if not path.is_symlink() and path.is_file():
                    # Preserve ComfyUI's first-root-wins lookup order.
                    files_by_name.setdefault(name, path)
    return files_by_name


def _read_categories():
    try:
        config = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(config, dict) or not isinstance(config.get("categories"), dict):
        raise ValueError("Expected categories")
    return config["categories"]


def read_worker_catalog():
    """Re-read worker-local configuration on refresh. No opt-in publishes nothing."""
    return {key: sorted(_category_files(key, value)) for key, value in _read_categories().items()}


def resolve_worker_model(category: str, name: str) -> Path:
    """Resolve only a published filename, never join an untrusted workflow path."""
    if not _valid_key(category) or not _valid_name(name):
        raise ValueError("Invalid model category or filename")
    try:
        options = _read_categories()[category]
        return _category_files(category, options)[name].resolve(strict=True)
    except (KeyError, OSError) as exc:
        raise ValueError(f"Model unavailable in worker catalog category '{category}'") from exc


@server.PromptServer.instance.routes.get(WORKER_ROUTE)
async def worker_model_catalog(request):
    try:
        categories = await asyncio.to_thread(read_worker_catalog)
    except (OSError, ValueError):
        return web.json_response({"error": "Check worker model_catalog.json"}, status=500, headers=NO_CACHE)
    return web.json_response({"categories": categories}, headers=NO_CACHE)


async def _fetch_catalog(session, worker):
    worker_id = str(worker["id"]).strip()
    status = {"id": worker_id, "name": worker.get("name") or worker_id, "ok": False}
    try:
        async with session.get(
            build_worker_url(worker, WORKER_ROUTE),
            timeout=aiohttp.ClientTimeout(total=5),
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                status["error"] = f"Model catalog returned HTTP {response.status}"
                return status, {}
            payload = await response.json()
        categories = payload.get("categories") if isinstance(payload, dict) else None
        if not isinstance(categories, dict) or not all(
            _valid_key(key) and isinstance(names, list) and all(map(_valid_name, names))
            for key, names in categories.items()
        ):
            raise ValueError("Invalid model catalog")
    except (aiohttp.ClientError, asyncio.TimeoutError):
        status["error"] = "Could not retrieve worker model catalog"
        return status, {}
    except (AttributeError, TypeError, ValueError):
        status["error"] = "Invalid worker configuration or model catalog"
        return status, {}

    status["ok"] = True
    return status, categories


@server.PromptServer.instance.routes.get("/distributed/model_catalog")
async def model_catalog(request):
    # Never accept worker URLs or paths from the browser. The same selected
    # model must work on every enabled direct worker that can receive the job.
    workers = [
        worker for worker in load_config().get("workers", [])
        if isinstance(worker, dict) and str(worker.get("id") or "").strip()
        and worker.get("enabled") is True and worker.get("type") != "serverless"
    ]
    results = []
    if workers:
        session = await get_client_session()
        results = await asyncio.gather(*(_fetch_catalog(session, worker) for worker in workers))

    statuses = [status for status, _ in results]
    complete = bool(results) and all(status["ok"] for status in statuses)
    categories = {}
    if complete:
        catalogs = [catalog for _, catalog in results]
        for key in catalogs[0]:
            if all(key in catalog for catalog in catalogs):
                categories[key] = sorted(set.intersection(*(set(catalog[key]) for catalog in catalogs)))
    return web.json_response(
        {"categories": categories, "workers": statuses, "complete": complete}, headers=NO_CACHE
    )
