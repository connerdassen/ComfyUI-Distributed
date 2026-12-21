import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch


ROOT = Path(__file__).resolve().parents[2]


def _load_module(models):
    # Keep route tests independent of the ComfyUI runtime and real networks.
    routes = SimpleNamespace(get=lambda path: lambda fn: fn)
    web = SimpleNamespace(json_response=lambda data, **kwargs: SimpleNamespace(data=data, **kwargs))
    stubs = {
        "server": SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=routes))),
        "folder_paths": SimpleNamespace(
            models_dir=models,
            folder_names_and_paths={"vae": ([models / "vae", models / "extra"], {".safetensors"})},
        ),
        "aiohttp": SimpleNamespace(web=web, ClientError=OSError, ClientTimeout=SimpleNamespace),
        "catalog_test.utils.config": SimpleNamespace(load_config=MagicMock()),
        "catalog_test.utils.network": SimpleNamespace(
            build_worker_url=lambda worker, route: worker["host"] + route,
            get_client_session=AsyncMock(),
        ),
    }
    spec = importlib.util.spec_from_file_location("catalog_test.api.model_catalog", ROOT / "api/model_catalog.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def _response(categories, status=200):
    http = MagicMock(status=status)
    http.__aenter__.return_value = http
    http.json = AsyncMock(return_value={"categories": categories})
    return http


class ModelCatalogTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.models = Path(temp.name) / "models"
        self.api = _load_module(self.models)
        self.api.CATALOG_FILE = Path(temp.name) / "model_catalog.json"

    def configure(self, categories):
        self.api.CATALOG_FILE.write_text(json.dumps({"categories": categories}), encoding="utf-8")

    def make_files(self, *names):
        for name in names:
            path = self.models / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    async def test_unconfigured_exposes_nothing_and_refresh_applies_exact_subset(self):
        self.make_files("vae/a.safetensors", "extra/a.safetensors", "extra/inner/b.safetensors", "vae/c.txt")
        self.assertEqual(self.api.read_worker_catalog(), {})
        self.configure({"vae": {}})
        result = await self.api.worker_model_catalog(None)
        self.assertEqual(result.data, {"categories": {"vae": ["a.safetensors", "inner/b.safetensors"]}})
        self.configure({"vae": {"include": ["inner/b.safetensors", "missing.safetensors"]}})
        self.assertEqual(self.api.read_worker_catalog(), {"vae": ["inner/b.safetensors"]})
        self.configure({"vae": {"include": []}})
        self.assertEqual(self.api.read_worker_catalog(), {"vae": []})

    async def test_resolver_matches_published_names_and_respects_root_order(self):
        self.make_files("vae/a.safetensors", "extra/a.safetensors", "extra/inner/b.safetensors", "vae/c.txt")
        self.configure({"vae": {"include": ["a.safetensors"]}})
        self.assertEqual(self.api.resolve_worker_model("vae", "a.safetensors"),
                         (self.models / "vae/a.safetensors").resolve())
        for name in ["inner/b.safetensors", "../a.safetensors", "c.txt", "/tmp/file", "D:/file"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.api.resolve_worker_model("vae", name)
        with self.assertRaises(ValueError):
            self.api.resolve_worker_model("other", "a.safetensors")

    async def test_llm_and_prompt_are_separate_and_links_hidden(self):
        self.make_files("LLM/GGUF/m.GGUF", "LLM/GGUF/a.md", "LLM/b.txt", "LLM/.private/a.txt", "other/c.txt")
        (self.models / "LLM/link.txt").symlink_to(self.models / "other/c.txt")
        (self.models / "LLM/link").symlink_to(self.models / "other", target_is_directory=True)
        example = json.loads((ROOT / "model_catalog.example.json").read_text())["categories"]
        self.configure({key: example[key] for key in ("llm", "system_prompt")})
        self.assertEqual(self.api.read_worker_catalog(), {
            "llm": ["GGUF/m.GGUF"], "system_prompt": ["GGUF/a.md", "b.txt"],
        })
        self.assertEqual(self.api.resolve_worker_model("llm", "GGUF/m.GGUF"),
                         (self.models / "LLM/GGUF/m.GGUF").resolve())
        for name in ["GGUF/m.GGUF", "link.txt", "link/c.txt"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.api.resolve_worker_model("system_prompt", name)

    async def test_rejects_bad_config_without_disclosing_paths(self):
        for options in [
            {"folder": "../outside"}, {"folder": "/tmp"}, {"folder": "custom_nodes"},
            {"include": ["../outside"]}, {"include": ["C:/outside"]}, {"include": [r"a\..\b"]},
            {"include": None}, {"includes": []}, {"extensions": "txt"},
        ]:
            with self.subTest(options=options):
                self.configure({"vae": options})
                result = await self.api.worker_model_catalog(None)
                self.assertEqual(result.status, 500)
                self.assertEqual(set(result.data), {"error"})
                self.assertNotIn(str(self.models), result.data["error"])

    async def test_master_only_contacts_enabled_configured_workers_and_intersects(self):
        self.api.load_config.return_value = {"workers": [
            {"id": 1, "host": "http://one", "enabled": True},
            {"id": 2, "host": "http://two", "enabled": True, "type": "remote"},
            {"id": 3, "enabled": True, "type": "serverless"},
            {"id": 4, "enabled": False},
            {"id": " ", "enabled": True},
            {"enabled": True},
        ]}
        session = MagicMock()
        self.api.get_client_session.return_value = session
        session.get.side_effect = [
            _response({"vae": ["b", "a", "c"], "llm": ["m"]}),
            _response({"vae": ["b", "a", "d"]}),
        ]
        result = await self.api.model_catalog(SimpleNamespace(query={"url": "http://other"}))
        self.assertTrue(result.data["complete"])
        self.assertEqual(result.data["categories"], {"vae": ["a", "b"]})
        self.assertEqual([status["id"] for status in result.data["workers"]], ["1", "2"])
        self.assertEqual([call.args[0] for call in session.get.call_args_list], [
            "http://one/distributed/worker_model_catalog", "http://two/distributed/worker_model_catalog",
        ])
        for call in session.get.call_args_list:
            self.assertFalse(call.kwargs["allow_redirects"])
            self.assertGreater(call.kwargs["timeout"].total, 0)

    async def test_no_workers_and_partial_failures_return_no_choices(self):
        self.api.load_config.return_value = {"workers": []}
        result = await self.api.model_catalog(None)
        self.assertEqual(result.data, {"categories": {}, "workers": [], "complete": False})
        self.api.get_client_session.assert_not_awaited()
        self.api.load_config.return_value = {"workers": [
            {"id": 1, "host": "http://one", "enabled": True},
            {"id": 2, "host": "http://two", "enabled": True},
        ]}
        session = MagicMock()
        self.api.get_client_session.return_value = session
        for failure in [
            _response({}, status=302), _response({"vae": ["../x"]}), _response(None), asyncio.TimeoutError(),
        ]:
            with self.subTest(failure=failure):
                session.get.side_effect = [_response({"vae": ["a"]}), failure]
                result = await self.api.model_catalog(None)
                self.assertFalse(result.data["complete"])
                self.assertEqual(result.data["categories"], {})
                self.assertTrue(result.data["workers"][0]["ok"])
                self.assertFalse(result.data["workers"][1]["ok"])
                self.assertIn("error", result.data["workers"][1])
