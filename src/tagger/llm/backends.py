"""Where the LLM runs: a local Hugging Face model or Amazon Bedrock."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class Reply:
    """Text plus what it cost to get it."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class LocalHF:
    """Chat model from the Hugging Face Hub, run on this machine."""

    kind = "local"

    def __init__(
        self,
        model: str,
        device: str = "auto",
        quantize: str = "none",
        chat_template_kwargs: dict | None = None,
        **_,
    ):
        self.model_id = model
        self.device_pref = device
        self.quantize = quantize
        self.template_kwargs = chat_template_kwargs or {}
        self._model = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from tagger.common.device import fp16_ok, pick_device

        self.device = pick_device(self.device_pref)
        dtype = torch.float16 if fp16_ok(self.device) else torch.float32
        kwargs = {"dtype": dtype}
        if self.quantize == "4bit":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
            kwargs["device_map"] = {"": 0}
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        if self.quantize != "4bit":
            self._model.to(self.device)
        self._model.eval()
        log.info("%s on %s (%s, %s)", self.model_id, self.device, dtype, self.quantize)

    def chat(self, messages: list[dict], max_tokens: int = 384) -> Reply:
        """Greedy generation for a list of ``{"role", "content"}`` messages."""
        import torch

        if self._model is None:
            self._load()
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.template_kwargs
        )
        inputs = self.tok(prompt, return_tensors="pt").to(self._model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            )
        new = out[0, inputs["input_ids"].shape[1] :]
        return Reply(
            self.tok.decode(new, skip_special_tokens=True),
            int(inputs["input_ids"].shape[1]),
            int(len(new)),
            time.perf_counter() - t0,
        )


class VLLM:
    """Batched generation with vLLM. Output is constrained to the tag JSON schema."""

    kind = "vllm"

    def __init__(
        self,
        model: str,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.9,
        chat_template_kwargs: dict | None = None,
        schema: dict | None = None,
        engine_args: dict | None = None,
        **_,
    ):
        self.model_id = model
        self.engine_args = engine_args or {}
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.template_kwargs = chat_template_kwargs or {}
        self.schema = schema
        self._llm = None

    def _params(self, max_tokens: int):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        so = StructuredOutputsParams(json=self.schema) if self.schema else None
        return SamplingParams(
            temperature=0, max_tokens=max_tokens, repetition_penalty=1.05, structured_outputs=so
        )

    def chat_batch(self, conversations: list[list[dict]], max_tokens: int = 384) -> list[Reply]:
        """One reply per conversation; latency is the batch time split evenly."""
        if self._llm is None:
            from vllm import LLM

            self._llm = LLM(
                self.model_id,
                max_model_len=self.max_model_len,
                gpu_memory_utilization=self.gpu_memory_utilization,
                **self.engine_args,
            )
        t0 = time.perf_counter()
        outs = self._llm.chat(
            conversations,
            self._params(max_tokens),
            chat_template_kwargs=self.template_kwargs or None,
            use_tqdm=True,
        )
        each = (time.perf_counter() - t0) / max(len(outs), 1)
        return [
            Reply(o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids), each)
            for o in outs
        ]

    def chat(self, messages: list[dict], max_tokens: int = 384) -> Reply:
        """Single conversation."""
        return self.chat_batch([messages], max_tokens)[0]


class Bedrock:
    """Bedrock Converse API. Credentials come from the usual AWS profile/env, never from code."""

    kind = "bedrock"

    def __init__(self, model: str, region: str = "ap-south-1", client=None, **_):
        self.model_id = model
        self.region = region
        self._client = client

    def chat(self, messages: list[dict], max_tokens: int = 384) -> Reply:
        """One Converse call."""
        if self._client is None:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=self.region)
        msgs = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages]
        t0 = time.perf_counter()
        r = self._client.converse(
            modelId=self.model_id,
            messages=msgs,
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
        )
        text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
        u = r["usage"]
        return Reply(text, u["inputTokens"], u["outputTokens"], time.perf_counter() - t0)


def make_backend(cfg: dict, region: str = "ap-south-1", schema: dict | None = None):
    """Build a backend from one ``llm.backends`` entry."""
    kind = cfg["kind"]
    if kind == "local":
        return LocalHF(**cfg)
    if kind == "vllm":
        return VLLM(schema=schema, **cfg)
    if kind == "bedrock":
        return Bedrock(region=region, **cfg)
    raise ValueError(f"unknown backend kind: {kind}")
