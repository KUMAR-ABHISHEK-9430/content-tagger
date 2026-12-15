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


def make_backend(cfg: dict, region: str = "ap-south-1"):
    """Build a backend from one ``llm.backends`` entry."""
    kind = cfg["kind"]
    if kind == "local":
        return LocalHF(**cfg)
    if kind == "bedrock":
        return Bedrock(region=region, **cfg)
    raise ValueError(f"unknown backend kind: {kind}")
