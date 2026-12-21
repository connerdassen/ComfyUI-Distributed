"""Optional, text-only GGUF generation and extraction of image prompt fields.

The ChatML planning convention and canvas rounding follow GPrompts (MIT).
See docs/third-party/GPrompts-LICENSE. No other node pack is imported.
"""
import inspect
import json
import math
import re

from comfy_api.v0_0_2 import io


def _fields(response, prompt_key, ratio_key, megapixels, multiple):
    plan, separator, answer = response.partition("</think>")
    if not separator:
        plan, answer = "", response
    plan = plan.removeprefix("<think>").strip()
    answer = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", answer.strip()).strip()
    ratio = ""
    if prompt_key and "{" in answer:
        try:
            obj, _ = json.JSONDecoder().raw_decode(answer[answer.index("{"):])
        except ValueError:
            obj = {}
        if isinstance(obj, dict) and isinstance(obj.get(prompt_key), str):
            answer = obj[prompt_key].strip()
            ratio = str(obj.get(ratio_key, ""))
        elif answer.startswith("{") and json.dumps(prompt_key) in answer:
            raise ValueError("Incomplete or invalid prompt JSON. Check the template and generation budget.")
    if not answer:
        raise ValueError("Empty prompt. Check the generation budget.")
    pair = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[:：xX×/]\s*(\d+(?:\.\d+)?)\s*", ratio)
    w, h = map(float, pair.groups()) if pair else (1.0, 1.0)
    if not (w > 0 and h > 0 and 1 / 32 <= w / h <= 32):
        w = h = 1.0
    side = math.sqrt(megapixels) * 1024
    factor = math.sqrt(w / h)
    width = max(1, round(side * factor / multiple)) * multiple
    height = max(1, round(side / factor / multiple)) * multiple
    return answer, plan, width, height, max(1, round(side / 32)) * 32


def _generate(llm, system, text, thinking, plan_tokens, max_new_tokens, sampling, check, progress):
    """Stream cancellable ChatML completions. A capped plan uses a fresh context."""
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    prompt += f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    if thinking:
        prompt += "<think>\n"
    else:
        prompt += "<think>\n\n</think>\n\n"
    params = inspect.signature(llm.create_completion).parameters
    if "present_penalty" in params and "presence_penalty" not in params:
        sampling["present_penalty"] = sampling.pop("presence_penalty")
    if not any(v.kind == inspect.Parameter.VAR_KEYWORD for v in params.values()):
        sampling = {k: v for k, v in sampling.items() if k in params}
    result = ""
    remaining = max_new_tokens
    while remaining > 0:
        check()
        tokens = llm.tokenize(prompt.encode(), add_bos=False, special=True)
        budget = min(remaining, llm.n_ctx() - len(tokens) - 1)
        if budget < 1:
            raise ValueError("Increase context_length to fit the prompt and answer.")
        llm.reset()
        clear = getattr(getattr(llm, "_ctx", None), "memory_clear", None)
        if clear:
            try:
                clear(True)
            except TypeError:
                clear()
        chunks = llm.create_completion(prompt, max_tokens=budget, stream=True, **sampling)
        try:
            for index, chunk in enumerate(chunks, 1):
                check()
                progress.update(1)
                result += chunk["choices"][0].get("text") or ""
                if thinking and "</think>" not in result and 0 < plan_tokens <= index:
                    result = result.rstrip() + "\n</think>\n\n"
                    prompt += result
                    remaining -= index
                    thinking = False
                    break
            else:
                if thinking and "</think>" not in result:
                    raise ValueError("No answer after planning. Increase max_new_tokens or set plan_tokens.")
                return result
        finally:
            chunks.close()
    raise ValueError("No tokens left for the answer. Reduce plan_tokens.")


class DistributedGGUFGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DistributedGGUFGenerate", display_name="Distributed GGUF Generate", category="utils",
            description="Generate text on a worker with a ChatML GGUF and optional system prompt file.",
            inputs=[
                io.String.Input("model", force_input=True, tooltip="Worker catalog category llm"),
                io.String.Input("system_prompt", force_input=True, optional=True,
                                tooltip="Worker catalog category system_prompt"),
                io.String.Input("text", multiline=True, default="", dynamic_prompts=True),
                io.Int.Input("seed", default=0, min=0, max=2**53-1, control_after_generate=True),
                io.Int.Input("context_length", default=8192, min=256, max=262144),
                io.Int.Input("max_new_tokens", default=2048, min=1, max=131072),
                io.Int.Input("gpu_layers", default=-1, min=-1, max=1024),
                io.Float.Input("temperature", default=1.0, min=0, max=5, step=0.01),
                io.Float.Input("top_p", default=0.95, min=0, max=1, step=0.01),
                io.Int.Input("top_k", default=20, min=0, max=4096),
                io.Float.Input("presence_penalty", default=0.0, min=-2, max=2, step=0.01),
                io.Boolean.Input("enable_thinking", default=False),
                io.Int.Input("plan_tokens", default=-1, min=-1, max=131072,
                             tooltip="Positive values cap planning. Use -1 to let the model stop."),
                io.Boolean.Input("flash_attn", default=True),
            ],
            outputs=[io.String.Output(display_name="response")],
        )

    @classmethod
    def execute(cls, model, text, seed, context_length, max_new_tokens, gpu_layers, temperature,
                top_p, top_k, presence_penalty, enable_thinking, plan_tokens, flash_attn, system_prompt=None):
        from ..api.model_catalog import resolve_worker_model
        from comfy import model_management
        from comfy.utils import ProgressBar
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError("Install llama-cpp-python on the worker for Distributed GGUF Generate.") from exc

        path = resolve_worker_model("llm", model)
        system = (resolve_worker_model("system_prompt", system_prompt).read_text(encoding="utf-8").strip()
                  if system_prompt else "")
        options = dict(model_path=str(path), n_ctx=context_length, n_gpu_layers=gpu_layers, verbose=False)
        params = inspect.signature(Llama.__init__).parameters
        if "flash_attn" in params:
            options["flash_attn"] = flash_attn
        elif "flash_attn_type" in params and not flash_attn:
            options["flash_attn_type"] = 0
        if gpu_layers:
            # llama.cpp allocates outside the ComfyUI model manager.
            model_management.unload_all_models()
            model_management.soft_empty_cache()
        llm = Llama(**options)
        try:
            sampling = dict(seed=seed & 0xFFFFFFFF, temperature=temperature, top_p=top_p, top_k=top_k,
                            presence_penalty=presence_penalty, repeat_penalty=1.0, min_p=0.0,
                            stop=["<|im_end|>", "<|endoftext|>"])
            response = _generate(llm, system, text, enable_thinking, plan_tokens, max_new_tokens, sampling,
                                 model_management.throw_exception_if_processing_interrupted,
                                 ProgressBar(max_new_tokens))
            return io.NodeOutput(response)
        finally:
            llm.close()


class DistributedPromptFields(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DistributedPromptFields", display_name="Distributed Prompt Fields", category="utils",
            description="Extract plain text or JSON fields, optional thinking and canvas dimensions.",
            inputs=[
                io.String.Input("response", force_input=True),
                io.String.Input("prompt_key", default="prompt", tooltip="Leave empty for plain text."),
                io.String.Input("ratio_key", default="aspect_ratio"),
                io.Float.Input("target_megapixels", default=1.0, min=0.0625, max=16.0, step=0.0625),
                io.Int.Input("multiple", default=16, min=1, max=256),
            ],
            outputs=[io.String.Output(display_name="text"), io.String.Output(display_name="thinking"),
                     io.Int.Output(display_name="width"), io.Int.Output(display_name="height"),
                     io.Int.Output(display_name="resolution")],
        )

    @classmethod
    def execute(cls, response, prompt_key, ratio_key, target_megapixels, multiple):
        return io.NodeOutput(*_fields(response, prompt_key, ratio_key, target_megapixels, multiple))
