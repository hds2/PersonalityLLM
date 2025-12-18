import os
import time
import pickle
import pandas as pd
import re
from typing import Any, List, Optional, Dict, Tuple

import torch
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    GenerationConfig,
)
from peft import PeftModel


# =========================
# USER SETTINGS (EDIT HERE)
# =========================

# Choose ONE model per run: "gemma2" / "llama3_1" / "qwen2_5"
MODEL_TYPE = "gemma2"

# Base model paths
GEMMA2_BASE = "/root/autodl-tmp/LLM-Research/gemma-2-9b-it"
LLAMA31_BASE = "/root/autodl-tmp/LLM-Research/llama-3.1"   # change to your actual path
QWEN25_BASE = "/root/autodl-tmp/LLM-Research/qwen2.5"      # change to your actual path

# LoRA checkpoint paths (set None to disable LoRA)
GEMMA2_LORA = "/root/autodl-tmp/output/prolific/reg/Honesty-Humility/checkpoint-720"
LLAMA31_LORA = None
QWEN25_LORA = None

# Prompt pkl path (DataFrame with columns: participantid, question)
PROMPT_PKL_PATH = "/root/autodl-tmp/prolific-promt/reg/questions_factors_reg_Honesty-Humility01.pkl"

# Output folder
OUTPUT_FOLDER = "output_data/test/"

# Generation
MAX_NEW_TOKENS = 150

# Skip too-long prompts
USE_TOKEN_LIMIT = True
MAX_PROMPT_TOKENS = 6000
MAX_PROMPT_CHARS_FALLBACK = 15000


# =========================
# UTILITIES
# =========================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    try:
        if isinstance(x, float) and pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x)


def extract_first_label(text: str) -> Optional[str]:
    """Extract first label: high/medium/low (case-insensitive)."""
    m = re.search(r"\b(high|medium|low)\b", text, flags=re.IGNORECASE)
    return m.group(1).lower() if m else None


def _get_input_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        dev = getattr(model, "device", None)
        return dev if dev is not None else torch.device("cpu")


def _render_chat_if_possible(tokenizer: AutoTokenizer, prompt: str) -> str:
    if tokenizer is None:
        return prompt
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": prompt}]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt
    return prompt


def prompt_too_long(tokenizer: Optional[AutoTokenizer], prompt: str) -> bool:
    """Token-based length guard with char-based fallback."""
    if not USE_TOKEN_LIMIT or tokenizer is None:
        return len(prompt) > MAX_PROMPT_CHARS_FALLBACK

    rendered = _render_chat_if_possible(tokenizer, prompt)

    try:
        n = len(tokenizer.encode(rendered, add_special_tokens=False))
        return n > MAX_PROMPT_TOKENS
    except Exception:
        return len(rendered) > MAX_PROMPT_CHARS_FALLBACK


def save_failed_cases(folder: str, failed_rows: List[Tuple[str, str]]) -> None:
    if not failed_rows:
        return
    fp = os.path.join(folder, "failed_cases.txt")
    with open(fp, "w", encoding="utf-8") as f:
        for pid, err in failed_rows:
            f.write(f"Participant: {pid}, Error: {err}\n")


# =========================
# LLM WRAPPERS (ONLY ONE WILL BE INSTANTIATED)
# =========================
class _HFChatLLM(LLM):
    tokenizer: Any = None
    model: Any = None
    max_new_tokens: int = 512  # 必须声明，否则 self.max_new_tokens=... 会报错

    class Config:
        arbitrary_types_allowed = True  # 允许 tokenizer/model 这种复杂对象
        extra = "forbid"                # 禁止新增字段，避免隐藏 bug

    def _chat_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        stop: Optional[List[str]] = None,
        **gen_kwargs: Any,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        input_device = _get_input_device(self.model)
        model_inputs = self.tokenizer([rendered], return_tensors="pt").to(input_device)

        kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
        kwargs.update(gen_kwargs or {})

        # 补齐 eos/pad，避免停止不一致或告警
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

        if stop:
            for s in stop:
                if s and s in text:
                    text = text.split(s)[0]
        return text


class Gemma2_LLM(_HFChatLLM):
    """Gemma2 with optional 4-bit + LoRA."""

    def __init__(self, model_name_or_path: str, lora_path: Optional[str], max_new_tokens: int):
        super().__init__(max_new_tokens=max_new_tokens)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        print("Creating tokenizer (Gemma2)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)

        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Creating model (Gemma2)...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map="cuda",
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
            trust_remote_code=True,
        ).eval()

        if lora_path:
            print(f"Loading LoRA (Gemma2): {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, model_id=lora_path, is_trainable=False).eval()

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        return self._chat_generate(prompt, max_new_tokens=self.max_new_tokens, stop=stop, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "Gemma2_LLM"


class LLaMA3_1_LLM(_HFChatLLM):
    """LLaMA 3.1 with optional LoRA."""

    def __init__(self, model_name_or_path: str, lora_path: Optional[str], max_new_tokens: int):
        super().__init__(max_new_tokens=max_new_tokens)

        print("Creating tokenizer (LLaMA3.1)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)

        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Creating model (LLaMA3.1)...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()

        if lora_path:
            print(f"Loading LoRA (LLaMA3.1): {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, model_id=lora_path, is_trainable=False).eval()

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        return self._chat_generate(prompt, max_new_tokens=self.max_new_tokens, stop=stop, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "LLaMA3_1_LLM"


class Qwen2_5_LLM(_HFChatLLM):
    """Qwen2.5 with optional LoRA and GenerationConfig."""

    def __init__(self, model_name_or_path: str, lora_path: Optional[str], max_new_tokens: int):
        super().__init__(max_new_tokens=max_new_tokens)

        print("Creating tokenizer (Qwen2.5)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)

        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Creating model (Qwen2.5)...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()

        if lora_path:
            print(f"Loading LoRA (Qwen2.5): {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, model_id=lora_path, is_trainable=False).eval()

        try:
            self.model.generation_config = GenerationConfig.from_pretrained(model_name_or_path)
        except Exception:
            pass

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        return self._chat_generate(prompt, max_new_tokens=self.max_new_tokens, stop=stop, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "Qwen2_5_LLM"


# =========================
# MODEL BUILDER (LOAD ONLY ONE MODEL)
# =========================
def build_llm() -> LLM:
    """
    Hard guarantee:
    - Only ONE model is instantiated here based on MODEL_TYPE.
    - Other models are not loaded.
    """
    t = MODEL_TYPE.lower().strip()

    if t == "gemma2":
        return Gemma2_LLM(GEMMA2_BASE, GEMMA2_LORA, MAX_NEW_TOKENS)

    if t == "llama3_1":
        return LLaMA3_1_LLM(LLAMA31_BASE, LLAMA31_LORA, max(256, MAX_NEW_TOKENS))

    if t == "qwen2_5":
        return Qwen2_5_LLM(QWEN25_BASE, QWEN25_LORA, max(256, MAX_NEW_TOKENS))

    raise ValueError("MODEL_TYPE must be one of: gemma2, llama3_1, qwen2_5")


# =========================
# INFERENCE + SAVE
# =========================
def get_answer(prompt: str, llm: LLM) -> str:
    # 如需采样可在这里加参数：temperature/top_p/do_sample 等
    return llm(prompt)


def save_answer() -> pd.DataFrame:
    llm = build_llm()  # IMPORTANT: only called once -> only one model is loaded

    ensure_dir(OUTPUT_FOLDER)
    existing_files = set(os.listdir(OUTPUT_FOLDER))

    with open(PROMPT_PKL_PATH, "rb") as f:
        questions = pickle.load(f)

    if not isinstance(questions, pd.DataFrame):
        raise TypeError("PROMPT_PKL_PATH must contain a pandas DataFrame.")
    if "participantid" not in questions.columns or "question" not in questions.columns:
        raise KeyError("Prompt DataFrame must have columns: participantid, question")

    questions = questions.reset_index(drop=True)

    print("===== Start generating answers =====")

    answers_rows: List[Tuple[str, str]] = []
    failed_cases: List[Tuple[str, str]] = []

    total = len(questions)

    for i, row in questions.iterrows():
        pid = _safe_str(row.get("participantid"))
        qtext = _safe_str(row.get("question"))

        if not pid:
            failed_cases.append((f"row_{i}", "Empty participantid"))
            continue

        out_name = f"{pid}.txt"
        if out_name in existing_files:
            continue

        if not qtext:
            failed_cases.append((pid, "Empty question"))
            continue

        if prompt_too_long(getattr(llm, "tokenizer", None), qtext):
            continue

        try:
            ans = get_answer(qtext, llm)
            answers_rows.append((pid, ans))

            out_fp = os.path.join(OUTPUT_FOLDER, out_name)
            with open(out_fp, "w", encoding="utf-8") as wf:
                wf.write(ans)

        except Exception as e:
            failed_cases.append((pid, str(e)))
            print(f"[ERROR] {pid}: {e}")

        print(f"===== {str(i).rjust(4, '0')} / {total} =====")

    save_failed_cases(OUTPUT_FOLDER, failed_cases)

    answers = pd.DataFrame(answers_rows, columns=["participantid", "answer"])

    print("===== Done =====")
    print(f"Saved folder: {OUTPUT_FOLDER}")
    print(f"New answers written: {len(answers)}")
    print(f"Failed: {len(failed_cases)}")
    return answers


if __name__ == "__main__":
    start_time = time.time()
    df = save_answer()
    end_time = time.time()
    print(f"Execution time: {end_time - start_time:.2f} seconds")
