"""GPU worker. Each command runs in its own process and exits when done, so
generation and training are never resident on the GPU at the same time.

    python -m bst.worker generate SPEC.json
    python -m bst.worker train    SPEC.json
    python -m bst.worker merge    SPEC.json
    python -m bst.worker memcheck SPEC.json   # phase: train | generate
    python -m bst.worker chat     SPEC.json

Requires the ``gpu`` extra (torch, transformers, peft, trl, bitsandbytes,
datasets). Imports are deferred so the controller runs without them.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path


def _model_source(ref: dict) -> tuple[str, str | None]:
    if ref.get("merged_path"):
        return ref["merged_path"], None
    return ref["base"], (ref.get("revision") or None)


def _load_model(ref: dict, load_in_4bit: bool, for_training: bool = False, bf16: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    src, rev = _model_source(ref)
    dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    quant = None
    if load_in_4bit:
        # Always quantize fresh from BF16/FP16 weights; never from a saved quantized checkpoint.
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(src, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(src, revision=rev, quantization_config=quant,
                                                 torch_dtype=dtype, device_map={"": 0})
    if ref.get("adapter") and not for_training:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ref["adapter"])
    return model, tok, dtype


def _peak_mem() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "device": torch.cuda.get_device_name(0),
            "total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30}


def cmd_generate(spec: dict) -> None:
    import torch
    from transformers import set_seed

    from .prompts import render_chat

    model, tok, _ = _load_model(spec["model"], spec.get("load_in_4bit", True))
    model.eval()
    tok.padding_side = "left"
    out: dict[str, list[str]] = {}
    for i, p in enumerate(spec["prompts"]):
        set_seed(int(spec["seed"]) + i)  # per-prompt seed: independent of batching
        text = render_chat(tok, p["text"])
        enc = tok(text, return_tensors="pt").to(model.device)
        sample = spec["temperature"] > 0
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=sample, temperature=spec["temperature"] if sample else None,
                                 top_p=spec["top_p"] if sample else None, max_new_tokens=spec["max_new_tokens"],
                                 num_return_sequences=spec["n"] if sample else 1, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out[p["task_id"]] = texts if sample else texts * spec["n"]
    Path(spec["output"]).write_text(json.dumps(out))
    print(json.dumps({"generated": len(out), **_peak_mem()}))


def _sft_config(hp: dict, output_dir: str, seed: int):
    from trl import SFTConfig

    names = {f.name for f in dataclasses.fields(SFTConfig)}
    kw = dict(output_dir=output_dir, num_train_epochs=hp["epochs"],
              per_device_train_batch_size=hp["micro_batch_size"], gradient_accumulation_steps=hp["grad_accum"],
              learning_rate=hp["learning_rate"], lr_scheduler_type=hp["lr_scheduler"], warmup_ratio=hp["warmup_ratio"],
              gradient_checkpointing=hp["gradient_checkpointing"], bf16=hp["bf16"], fp16=not hp["bf16"],
              logging_steps=1, save_strategy="no", report_to=[], seed=seed, data_seed=seed,
              completion_only_loss=True, max_length=hp["max_seq_len"], max_seq_length=hp["max_seq_len"])
    return SFTConfig(**{k: v for k, v in kw.items() if k in names})


def cmd_train(spec: dict) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTTrainer

    from .prompts import render_chat

    hp, seed = spec["hparams"], int(spec["seed"])
    set_seed(seed)
    ref = dict(spec["model"])
    if ref.get("adapter"):
        raise SystemExit("refusing to stack adapters: training parent must be base or a merged checkpoint")
    model, tok, _ = _load_model(ref, True, for_training=True, bf16=hp["bf16"])
    ds = load_dataset("json", data_files=spec["dataset"], split="train")
    eos = tok.eos_token or ""
    ds = ds.map(lambda r: {"prompt": render_chat(tok, r["prompt"]), "completion": r["completion"] + eos},
                remove_columns=[c for c in ds.column_names if c not in ("prompt", "completion")])
    lora = LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"],
                      target_modules=hp["target_modules"], bias="none", task_type="CAUSAL_LM")
    args = _sft_config(hp, spec["output_dir"] + "_trainer", seed)
    try:
        trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=lora)
    except TypeError:
        trainer = SFTTrainer(model=model, args=args, train_dataset=ds, tokenizer=tok, peft_config=lora)
    t0 = time.time()
    result = trainer.train()
    trainer.model.save_pretrained(spec["output_dir"])
    metrics = {"backend": "hf", "trained": True, "train_loss": result.training_loss,
               "steps": result.global_step, "seconds": time.time() - t0, **_peak_mem()}
    Path(spec["metrics_out"]).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


def cmd_merge(spec: dict) -> None:
    """Merge an accepted adapter into BF16 weights on CPU (never into quantized weights)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, rev = _model_source(spec["model"])
    model = AutoModelForCausalLM.from_pretrained(src, revision=rev, torch_dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, spec["adapter"]).merge_and_unload()
    model.save_pretrained(spec["output_dir"], safe_serialization=True)
    AutoTokenizer.from_pretrained(src, revision=rev).save_pretrained(spec["output_dir"])
    Path(spec["metrics_out"]).write_text(json.dumps({"backend": "hf", "merged": True}))


def cmd_chat(spec: dict) -> None:
    """Greedy answers from a model (optionally also from its base, with the adapter switched off)."""
    import contextlib

    import torch

    from .prompts import render_chat

    model, tok, _ = _load_model(spec["model"], spec.get("load_in_4bit", True))
    model.eval()
    has_adapter = bool(spec["model"].get("adapter")) and hasattr(model, "disable_adapter")

    def answer(text: str, use_adapter: bool = True) -> str:
        enc = tok(render_chat(tok, text), return_tensors="pt").to(model.device)
        ctx = contextlib.nullcontext() if use_adapter or not has_adapter else model.disable_adapter()
        with torch.no_grad(), ctx:
            out = model.generate(**enc, do_sample=False, max_new_tokens=int(spec.get("max_new_tokens", 512)),
                                 pad_token_id=tok.pad_token_id)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    if spec.get("interactive"):
        print(f"Chatting with {spec['model']['id']} (greedy). Empty line or 'exit' quits.", flush=True)
        while True:
            try:
                text = input("\nyou> ").strip()
            except EOFError:
                break
            if not text or text.lower() in ("exit", "quit"):
                break
            print(f"\n{spec['model']['id']}> {answer(text)}", flush=True)
        return
    results = []
    for text in spec["prompts"]:
        row = {"prompt": text, "answer": answer(text)}
        if spec.get("compare_base") and has_adapter:
            row["base_answer"] = answer(text, use_adapter=False)
        results.append(row)
    Path(spec["output"]).write_text(json.dumps({"model": spec["model"]["id"], "results": results, **_peak_mem()}))


def cmd_memcheck(spec: dict) -> None:
    """Measure peak CUDA memory for ONE max-length training step, or for generation
    at the intended rollout length. Run each phase in its own process."""
    import torch

    phase = spec["phase"]
    torch.cuda.reset_peak_memory_stats()
    report = {"phase": phase, "model": spec["model"]}
    try:
        if phase == "train":
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            hp = spec["hparams"]
            model, tok, _ = _load_model(spec["model"], True, for_training=True, bf16=hp["bf16"])
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=hp["gradient_checkpointing"])
            model = get_peft_model(model, LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"],
                                                     lora_dropout=hp["lora_dropout"], target_modules=hp["target_modules"],
                                                     task_type="CAUSAL_LM"))
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=hp["learning_rate"])
            ids = torch.randint(100, tok.vocab_size - 1, (hp["micro_batch_size"], hp["max_seq_len"]), device=model.device)
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            opt.step()
            report.update(seq_len=hp["max_seq_len"], micro_batch=hp["micro_batch_size"], loss=float(loss))
        else:
            model, tok, _ = _load_model(spec["model"], spec.get("load_in_4bit", True))
            ids = torch.randint(100, tok.vocab_size - 1, (1, spec["prompt_tokens"]), device=model.device)
            with torch.no_grad():
                model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=0.8,
                               max_new_tokens=spec["max_new_tokens"], min_new_tokens=spec["max_new_tokens"],
                               num_return_sequences=spec["n"], pad_token_id=tok.pad_token_id or tok.eos_token_id)
            report.update(prompt_tokens=spec["prompt_tokens"], new_tokens=spec["max_new_tokens"], n=spec["n"])
        report.update(ok=True, **_peak_mem())
    except torch.cuda.OutOfMemoryError as e:
        report.update(ok=False, error="CUDA OOM", detail=str(e)[:500], **_peak_mem())
    Path(spec["output"]).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


COMMANDS = {"generate": cmd_generate, "train": cmd_train, "merge": cmd_merge, "memcheck": cmd_memcheck,
            "chat": cmd_chat}


def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2 or argv[0] not in COMMANDS:
        raise SystemExit(f"usage: python -m bst.worker {{{'|'.join(COMMANDS)}}} SPEC.json")
    COMMANDS[argv[0]](json.loads(Path(argv[1]).read_text()))


if __name__ == "__main__":
    main()
