"""
LLM.py

LangChain-compatible local LLM wrappers (no LoRA):
- Gemma2_LLM (optional 4-bit quantization)
- LLaMA3_1_LLM
- Qwen2_5_LLM

Notes:
- Each class implements LangChain's LLM interface via `_call` and `_llm_type`.
- This file is intentionally minimal and does not include any CLI.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain.llms.base import LLM
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
)


def _apply_stop(text: str, stop: Optional[List[str]]) -> str:
    if not stop:
        return text
    for s in stop:
        if s and s in text:
            text = text.split(s)[0]
    return text


def _get_input_device(model: torch.nn.Module) -> torch.device:
    """
    Pick a safe device for inputs.
    For sharded models (device_map), input should be on the first parameter's device.
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        dev = getattr(model, "device", None)
        if dev is None:
            return torch.device("cpu")
        return dev


class _BaseChatLLM(LLM):
    """
    Shared base for chat-style causal LMs:
    - render chat template
    - tokenize
    - generate
    - slice generated ids to remove prompt tokens
    - decode only generated portion
    """

    tokenizer: AutoTokenizer = None
    model: AutoModelForCausalLM = None

    def __init__(
        self,
        model_name_or_path: str,
        *,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        trust_remote_code: bool = False,
        max_new_tokens: int = 512,
        use_fast: bool = False,
        load_generation_config: bool = False,
        quantization_config: Optional[BitsAndBytesConfig] = None,
    ):
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.max_new_tokens = max_new_tokens

        print("Creating tokenizer.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=use_fast)

        print("Creating model.")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            quantization_config=quantization_config,
        ).eval()

        # Optional generation config (useful for Qwen-like repos)
        if load_generation_config:
            try:
                self.model.generation_config = GenerationConfig.from_pretrained(model_name_or_path)
            except Exception:
                pass

        # Ensure pad token exists (prevents warnings/errors on some models)
        if getattr(self.tokenizer, "pad_token", None) is None and getattr(self.tokenizer, "eos_token", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _render_chat(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _generate_text(
        self,
        rendered: str,
        *,
        stop: Optional[List[str]] = None,
        **gen_kwargs: Any,
    ) -> str:
        input_device = _get_input_device(self.model)
        model_inputs = self.tokenizer([rendered], return_tensors="pt").to(input_device)

        kwargs: Dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        kwargs.update(gen_kwargs or {})

        # Pass pad/eos ids to avoid warnings and ensure proper stopping.
        if "eos_token_id" not in kwargs and getattr(self.tokenizer, "eos_token_id", None) is not None:
            kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        if "pad_token_id" not in kwargs and getattr(self.tokenizer, "pad_token_id", None) is not None:
            kwargs["pad_token_id"] = self.tokenizer.pad_token_id

        with torch.inference_mode():
            generated_ids = self.model.generate(
                input_ids=model_inputs.input_ids,
                attention_mask=model_inputs.get("attention_mask", None),
                **kwargs,
            )

        prompt_len = model_inputs.input_ids.shape[1]
        gen_only_ids = generated_ids[:, prompt_len:]
        text = self.tokenizer.batch_decode(gen_only_ids, skip_special_tokens=True)[0].strip()
        return _apply_stop(text, stop)

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        rendered = self._render_chat(prompt)
        return self._generate_text(rendered, stop=stop, **kwargs)


class Gemma2_LLM(_BaseChatLLM):
    """
    Local Gemma2 wrapper with optional 4-bit quantization.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        load_in_4bit: bool = False,
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_compute_dtype: torch.dtype = torch.bfloat16,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        trust_remote_code: bool = True,
        max_new_tokens: int = 150,
        use_fast: bool = True,
    ):
        quant_config = None
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
            )

        super().__init__(
            model_name_or_path=model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            max_new_tokens=max_new_tokens,
            use_fast=use_fast,
            load_generation_config=False,
            quantization_config=quant_config,
        )

    @property
    def _llm_type(self) -> str:
        return "Gemma2_LLM"


class LLaMA3_1_LLM(_BaseChatLLM):
    """
    Local LLaMA 3.1 wrapper.
    Uses a system prompt by default.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        system_prompt: str = "You are a helpful assistant.",
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        trust_remote_code: bool = False,
        max_new_tokens: int = 512,
        use_fast: bool = False,
    ):
        self.system_prompt = system_prompt
        super().__init__(
            model_name_or_path=model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            max_new_tokens=max_new_tokens,
            use_fast=use_fast,
            load_generation_config=False,
            quantization_config=None,
        )

    def _render_chat(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @property
    def _llm_type(self) -> str:
        return "LLaMA3_1_LLM"


class Qwen2_5_LLM(_BaseChatLLM):
    """
    Local Qwen2.5 wrapper.
    Loads GenerationConfig from pretrained by default.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        trust_remote_code: bool = False,
        max_new_tokens: int = 512,
        use_fast: bool = False,
        force_cuda: bool = True,  # kept for backward-compat; prefer device_map="cuda"/"auto"
    ):
        self.force_cuda = force_cuda
        super().__init__(
            model_name_or_path=model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            max_new_tokens=max_new_tokens,
            use_fast=use_fast,
            load_generation_config=True,
            quantization_config=None,
        )

    def _generate_text(
        self,
        rendered: str,
        *,
        stop: Optional[List[str]] = None,
        **gen_kwargs: Any,
    ) -> str:
        # Optional legacy behavior: force inputs to CUDA if available.
        if self.force_cuda and torch.cuda.is_available():
            input_device = torch.device("cuda")
        else:
            input_device = _get_input_device(self.model)

        model_inputs = self.tokenizer([rendered], return_tensors="pt").to(input_device)

        kwargs: Dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        kwargs.update(gen_kwargs or {})

        if "eos_token_id" not in kwargs and getattr(self.tokenizer, "eos_token_id", None) is not None:
            kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        if "pad_token_id" not in kwargs and getattr(self.tokenizer, "pad_token_id", None) is not None:
            kwargs["pad_token_id"] = self.tokenizer.pad_token_id

        with torch.inference_mode():
            generated_ids = self.model.generate(
                input_ids=model_inputs.input_ids,
                attention_mask=model_inputs.get("attention_mask", None),
                **kwargs,
            )

        prompt_len = model_inputs.input_ids.shape[1]
        gen_only_ids = generated_ids[:, prompt_len:]
        text = self.tokenizer.batch_decode(gen_only_ids, skip_special_tokens=True)[0].strip()
        return _apply_stop(text, stop)

    @property
    def _llm_type(self) -> str:
        return "Qwen2_5_LLM"


__all__ = ["Gemma2_LLM", "LLaMA3_1_LLM", "Qwen2_5_LLM"]
