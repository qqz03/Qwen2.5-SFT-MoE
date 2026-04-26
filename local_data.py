# local_data.py
from pathlib import Path
from datasets import load_dataset, concatenate_datasets
import torch


def _find_files(root, suffixes=(".parquet", ".json", ".jsonl")):
    root  = Path(root)
    files = []
    for s in suffixes:
        files.extend(sorted(root.rglob(f"*{s}")))
    return [str(x) for x in files]


def load_local_dir(root):
    files = _find_files(root)
    if not files:
        raise FileNotFoundError(f"No dataset files found in {root}")
    if any(f.endswith(".parquet") for f in files):
        parquet_files = [f for f in files if f.endswith(".parquet")]
        return load_dataset("parquet", data_files=parquet_files, split="train")
    return load_dataset("json", data_files=files, split="train")


def normalize_chat_example(name, ex):
    """Normalize examples from all datasets into {prompt, response} format."""
    name = name.lower()

    if "lima" in name:
        conv = ex.get("conversations", [])
        if len(conv) >= 2:
            return {"prompt": str(conv[0]), "response": str(conv[1])}
        raise ValueError("Bad LIMA sample")

    if "slimorca" in name:
        msgs = ex.get("conversations", [])
        user, assistant = "", ""
        for m in msgs:
            role = m.get("from", m.get("role", "")).lower()
            val  = m.get("value", m.get("content", ""))
            if role in ["human", "user"] and not user:
                user = val
            elif role in ["gpt", "assistant"] and not assistant:
                assistant = val
        if user and assistant:
            return {"prompt": user, "response": assistant}
        # Fallback field names.
        if "question" in ex and "response" in ex:
            return {"prompt": ex["question"], "response": ex["response"]}
        raise ValueError("Bad SlimOrca sample")

    if "metamathqa" in name:
        q = ex.get("query", ex.get("question", ex.get("problem", "")))
        a = ex.get("response", ex.get("answer", ex.get("solution", "")))
        if q and a:
            return {"prompt": str(q), "response": str(a)}
        raise ValueError("Bad MetaMathQA sample")

    raise ValueError(f"Unsupported dataset name: {name}")


def tokenize_sft(tokenizer, prompt, response, max_length=512):
    """
    Convert a (prompt, response) pair into input_ids, attention_mask, and labels
    for training. Prompt labels are set to -100 and excluded from the loss, so
    only response tokens contribute to the language-modeling objective.
    """
    user_msgs = [{"role": "user", "content": prompt}]
    full_msgs = [
        {"role": "user",      "content": prompt},
        {"role": "assistant", "content": response},
    ]

    prompt_text = tokenizer.apply_chat_template(
        user_msgs, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )

    full_ids   = tokenizer(full_text,   truncation=True, max_length=max_length)
    prompt_ids = tokenizer(prompt_text, truncation=True, max_length=max_length)

    input_ids = full_ids["input_ids"]
    attn      = full_ids["attention_mask"]
    labels    = input_ids.copy()

    # Mask prompt labels with -100.
    prompt_len = min(len(prompt_ids["input_ids"]), len(labels))
    for i in range(prompt_len):
        labels[i] = -100

    # Filter samples whose response is fully truncated and therefore has no
    # valid gradient-contributing labels.
    has_valid_label = any(l != -100 for l in labels)
    if not has_valid_label:
        raise ValueError("Response fully truncated, no valid label tokens")

    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def _make_mapper(dataset_name, tokenizer, max_length):
    """Return a map function that catches failures and marks valid=False."""
    def mapper(ex):
        try:
            x = normalize_chat_example(dataset_name, ex)
            r = tokenize_sft(tokenizer, x["prompt"], x["response"], max_length)
            r["valid"] = True
            return r
        except Exception:
            return {
                "input_ids": [], "attention_mask": [], "labels": [], "valid": False
            }
    return mapper


def prepare_stage1_dataset(
    data_root, tokenizer, max_length,
    lima_max=1000, slimorca_max=4000, seed=42
):
    lima = load_local_dir(Path(data_root) / "LIMA").shuffle(seed=seed)
    slim = load_local_dir(Path(data_root) / "SlimOrca").shuffle(seed=seed)

    lima = lima.select(range(min(lima_max, len(lima))))
    slim = slim.select(range(min(slimorca_max, len(slim))))

    lima = lima.map(_make_mapper("LIMA",     tokenizer, max_length),
                    remove_columns=lima.column_names)
    slim = slim.map(_make_mapper("SlimOrca", tokenizer, max_length),
                    remove_columns=slim.column_names)

    lima = lima.filter(lambda x: x["valid"]).remove_columns(["valid"])
    slim = slim.filter(lambda x: x["valid"]).remove_columns(["valid"])

    print(f"  Stage1: LIMA={len(lima)}, SlimOrca={len(slim)}, "
          f"total={len(lima)+len(slim)}")
    return concatenate_datasets([lima, slim]).shuffle(seed=seed)


def prepare_stage2_dataset(
    data_root, tokenizer, max_length,
    metamath_max=5000, stage1_mix_ratio=0.15, seed=42
):
    math_ds = load_local_dir(Path(data_root) / "MetaMathQA").shuffle(seed=seed)
    math_ds = math_ds.select(range(min(metamath_max, len(math_ds))))
    math_ds = math_ds.map(_make_mapper("MetaMathQA", tokenizer, max_length),
                          remove_columns=math_ds.column_names)
    math_ds = math_ds.filter(lambda x: x["valid"]).remove_columns(["valid"])

    # Mix in Stage 1 data to mitigate forgetting.
    stage1 = prepare_stage1_dataset(
        data_root, tokenizer, max_length, seed=seed
    ).shuffle(seed=seed)
    mix_n      = min(int(len(math_ds) * stage1_mix_ratio), len(stage1))
    stage1_mix = stage1.select(range(mix_n))

    print(f"  Stage2: MetaMathQA={len(math_ds)}, Stage1 mix={len(stage1_mix)}, "
          f"total={len(math_ds)+len(stage1_mix)}")
    return concatenate_datasets([math_ds, stage1_mix]).shuffle(seed=seed)


class SFTCollator:
    """
    Collate features with tokenizer.pad_token_id (Qwen2.5 = 151645) for input
    padding and -100 for label padding so padded labels do not affect the loss.
    """
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, features):
        max_len    = max(len(x["input_ids"]) for x in features)
        input_ids  = []
        attn_masks = []
        labels     = []
        for x in features:
            pad = max_len - len(x["input_ids"])
            input_ids .append(x["input_ids"]      + [self.pad_id] * pad)
            attn_masks.append(x["attention_mask"]  + [0]          * pad)
            labels    .append(x["labels"]          + [-100]        * pad)
        return {
            "input_ids":      torch.tensor(input_ids,  dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels":         torch.tensor(labels,     dtype=torch.long),
        }
