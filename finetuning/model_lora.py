"""
model_lora.py

Gemma2 chat-style LoRA fine-tuning script, aligned with LLM_lora.py:
- Uses tokenizer.apply_chat_template(...) to render prompts
- Masks labels for the prompt part (only assistant tokens contribute to loss)
- Adds basic robustness for NaN/missing fields
- Optional train/eval split for quick sanity checks

You only need to edit the "USER SETTINGS" section.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import pandas as pd
import torch
import transformers
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

# =========================
# USER SETTINGS (EDIT HERE)
# =========================
TRAIN_JSON_PATH = "/root/autodl-tmp/prolific-train-self-data/train_data_prolific_selfclass_Agreeableness_120.json"
BASE_MODEL_PATH = "/root/autodl-tmp/LLM-Research/gemma-2-9b-it"

OUTPUT_DIR = "./output/prolific/selfclass/Agreeableness"
LOG_DIR = "./logs"

MAX_LENGTH = 1024

SEED = 42
DO_EVAL = True
EVAL_RATIO = 0.02  # 2% for quick check; set 0 to disable

# LoRA hyperparams
LORA_R = 8
LORA_ALPHA = 32
LORA_DROPOUT = 0.1

# =========================
# LOGGING
# =========================
logging.basicConfig(level=logging.INFO)
transformers.utils.logging.set_verbosity_info()
transformers.utils.logging.enable_default_handler()
transformers.utils.logging.enable_explicit_format()


def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and pd.isna(x):
        return ""
    return str(x)


# =========================
# TOKENIZATION / PREPROCESS
# =========================
def build_chat_prompt_text(user_text: str) -> str:
    """
    Build the model input string using the tokenizer's chat template.
    This keeps your training format consistent with inference in LLM_lora.py.
    """
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def process_func(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Example JSON entry:
      {
        "instruction": "...",
        "input": "...",
        "output": "..."
      }
    We train on: [user prompt + assistant output], masking user prompt labels as -100.
    """
    instruction = _safe_str(example.get("instruction"))
    inp = _safe_str(example.get("input"))
    output = _safe_str(example.get("output"))

    # Add a separator to avoid "instruction" and "input" concatenation ambiguity.
    user_content = instruction if not inp else f"{instruction}\n{inp}"

    # 1) Render prompt (ends with assistant generation prompt)
    prompt_text = build_chat_prompt_text(user_content)

    # 2) Tokenize prompt (template already includes special tokens)
    prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)

    # 3) Tokenize assistant target; append EOS to encourage clean stopping
    response_text = f"{output}{tokenizer.eos_token or ''}"
    response_tokens = tokenizer(response_text, add_special_tokens=False)

    input_ids = prompt_tokens["input_ids"] + response_tokens["input_ids"]
    attention_mask = prompt_tokens["attention_mask"] + response_tokens["attention_mask"]

    # Only assistant tokens contribute to loss
    labels = [-100] * len(prompt_tokens["input_ids"]) + response_tokens["input_ids"]

    # Truncate
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# =========================
# LOAD DATASET
# =========================
set_seed(SEED)

df = pd.read_json(TRAIN_JSON_PATH)
ds = Dataset.from_pandas(df)

# =========================
# LOAD TOKENIZER
# =========================
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)

# Ensure padding is defined
if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "right"

tokenized_ds = ds.map(process_func, remove_columns=ds.column_names)

# Optional quick label decode check (sanity)
sample_idx = 1 if len(tokenized_ds) > 1 else 0
decoded_labels = tokenizer.decode([x for x in tokenized_ds[sample_idx]["labels"] if x != -100])
print("===== Sanity check: decoded labels (assistant target) =====")
print(decoded_labels[:2000])
print("==========================================================")

# Optional split
if DO_EVAL and EVAL_RATIO and 0 < EVAL_RATIO < 1 and len(tokenized_ds) >= 10:
    split = tokenized_ds.train_test_split(test_size=EVAL_RATIO, seed=SEED, shuffle=True)
    train_dataset = split["train"]
    eval_dataset = split["test"]
else:
    train_dataset = tokenized_ds
    eval_dataset = None

# =========================
# LOAD MODEL + LORA
# =========================
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    device_map="cuda",
    torch_dtype=torch.bfloat16,
)

# Recommended when using gradient checkpointing
model.config.use_cache = False
model.enable_input_require_grads()

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
)

model = get_peft_model(model, lora_config)

# =========================
# TRAINING ARGS
# =========================
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=1e-4,
    warmup_ratio=0.03,

    logging_dir=LOG_DIR,
    logging_strategy="steps",
    logging_steps=10,
    report_to=["none"],

    save_strategy="steps",
    save_steps=1000,
    save_total_limit=2,
    save_on_each_node=True,

    gradient_checkpointing=True,
    bf16=True,

    evaluation_strategy="steps" if eval_dataset is not None else "no",
    eval_steps=200 if eval_dataset is not None else None,
    per_device_eval_batch_size=1 if eval_dataset is not None else None,

    dataloader_num_workers=2,
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)

trainer.train()
