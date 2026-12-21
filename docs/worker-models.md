# Worker model selection

Install this fork on the master and each direct worker. Use one copy of the extension per ComfyUI installation. The regular **Distributed Model Name** node keeps its existing STRING input named `text`, so saved workflows and API clients still work.

## Configure a worker

1. On the worker, copy [model_catalog.example.json](../model_catalog.example.json) to `model_catalog.json` beside the extension’s `__init__.py`. Missing configuration publishes nothing.
2. Keep the categories you want to advertise. An empty object uses the named ComfyUI model folder, its registered roots and default extensions. Use a single folder name under `models/` and an explicit extension list for other files. Add an optional `include` list to restrict a category to exact filenames. An empty list offers no files.
3. Enable the worker in the master’s Distributed panel. Connect **Distributed Model Name** to a loader's model input. Pick a category and a model. Use **Refresh worker models** after changing the worker configuration or files. A restart is unnecessary for a catalog change.

For example, the following configuration publishes all VAE files and a subset of the diffusion and language models.

```json
{
  "categories": {
    "vae": {},
    "diffusion_models": {"include": ["family/large.safetensors"]},
    "llm": {"folder": "LLM", "extensions": [".gguf"], "include": ["chat/model.gguf"]},
    "system_prompt": {"folder": "LLM", "extensions": [".txt", ".md"]}
  }
}
```

Names are relative to the selected folder and use forward slashes. The worker skips hidden files and symlinks. The master offers the intersection of exact names within each category across enabled, directly reachable workers. Matching names do not guarantee identical weights. Serverless workers are excluded. When the master also participates, make sure it has the selected model locally.

The **path** field keeps the saved selection if a worker goes offline or a file disappears. Choose another model to replace it, or enter a relative path manually. The category filters the list. The connected loader still looks in its own folder. If any worker cannot supply a valid catalog, the master withholds shared suggestions until the next successful refresh.

## How data travels

The browser reads `GET /distributed/model_catalog` on the master. The master contacts configured workers at `GET /distributed/worker_model_catalog`. This shares category names and relative file names. Anyone who can reach that worker endpoint can see its configured list. Keep the ports on a trusted network. The list is a discovery feature. Existing ComfyUI loaders still use their own file permissions and lookup rules.

When the browser cannot reach a worker directly, set `"proxy_controls": true` on that worker in the master's `gpu_config.json` before starting the master. Browser status, interruption and memory release then use the master’s own origin. The proxy accepts only those three operations for opted-in worker IDs.

## Optional prompt generation

**Distributed GGUF Generate** uses a text-only ChatML model. Install a compatible `llama-cpp-python` build on each executing machine. A master in delegate-only mode can run without this dependency. Link model names from the `llm` and optional `system_prompt` categories above. Both are checked against the worker’s published files at execution. The worker loads the model for the call and closes it before diffusion sampling. With GPU offload enabled the node releases cached ComfyUI weights before loading the GGUF.

**Distributed Prompt Fields** accepts plain text or a JSON object. Set the prompt and ratio keys to match the system prompt. For example, a response of `{"caption":"a ceramic bowl","shape":"3:2"}` uses keys `caption` and `shape`. The node separates an optional thinking block, rounds width and height to the selected multiple, and returns a square reference resolution rounded to 32 pixels. One target megapixel means 1024 × 1024 pixels. A missing ratio gives a square.

These two nodes implement text generation and field extraction independently of any prompt extension. They do not provide vision inference or the full feature set of other prompt packs. The ChatML planning convention and canvas calculation follow GPrompts, credited under its [MIT license](third-party/GPrompts-LICENSE).

## Returning text and numbers

Connect **Distributed Pack Values → Distributed Collector → Distributed Unpack Values**. Keep this collector separate from rendered media and set its transfer format to **exact**. Connect matching output sockets to Preview Any or other downstream nodes. Up to three strings, three integers, three floats and three booleans fit in one frame, limited to 98,296 bytes of UTF-8 JSON. Each output is a list in the collector's participant order. Unused inputs default to empty strings, zero or false. Values go through the collector as lossless data and can appear in the master's normal execution history.
