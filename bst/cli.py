"""Command-line entry point: ``bst <command> --config CONFIG.toml``."""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bst", description="Bounded, verifier-gated self-training controller")
    ap.add_argument("--config", "-c", help="TOML config file")
    ap.add_argument("--workspace", help="override workspace directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create workspace, register immutable base, write family-disjoint splits")
    sub.add_parser("check-splits", help="check train/dev/test for family, id, prompt, and test leakage")
    sub.add_parser("selftest", help="run verifier self-test (good/bad/timeout/nonterminating/tampering)")
    rp = sub.add_parser("round", help="run one generate -> verify -> train -> evaluate -> decide round")
    rp.add_argument("--sweep", action="store_true", help="train one candidate per training.lr_sweep value")
    rp.add_argument("--lr", type=float, help="override learning rate for this round")
    pp = sub.add_parser("promote", help="manually promote a held candidate")
    pp.add_argument("model_id")
    pp.add_argument("--reason", required=True)
    pp.add_argument("--force", action="store_true", help="override gate status (logged as forced_promotion)")
    rb = sub.add_parser("rollback", help="restore the previous accepted model")
    rb.add_argument("--reason", required=True)
    rr = sub.add_parser("reproduce", help="verify an archived model's hash and re-run its recorded evaluations")
    rr.add_argument("model_id")
    cs = sub.add_parser("confirm-sealed", help="evaluate on the sealed test split (rate-limited)")
    cs.add_argument("model_id")
    sub.add_parser("status", help="show lineage, rounds, and decisions")
    mp = sub.add_parser("manifest", help="print a round's manifest")
    mp.add_argument("round", type=int)
    sub.add_parser("consistency", help="check registry invariants and artifact hashes")
    sub.add_parser("doctor", help="check this PC for everything a real run needs (changes nothing)")
    qs = sub.add_parser("quickstart", help="pin + download a model and write a ready-to-run config")
    qs.add_argument("model", nargs="?", default="qwen2.5-coder-3b",
                    help="preset (qwen2.5-coder-1.5b | qwen2.5-coder-3b | qwen2.5-coder-7b) or owner/name")
    qs.add_argument("--local-path", help="use a model folder you already downloaded (safetensors, not GGUF)")
    qs.add_argument("--no-download", action="store_true", help="pin and write the config only")
    sub.add_parser("presets", help="list quickstart model presets")
    ch = sub.add_parser("chat", help="talk to a model (base or any registered adapter)")
    ch.add_argument("model_id", nargs="?", help="default: the current model")
    ch.add_argument("--prompt", help="one question (otherwise an interactive session)")
    ch.add_argument("--compare-base", action="store_true", help="also answer with the adapter switched off")
    ch.add_argument("--max-new-tokens", type=int, default=512)
    ex = sub.add_parser("export", help="merge an accepted model and (optionally) load it into Ollama")
    ex.add_argument("model_id", nargs="?", help="default: the current model")
    ex.add_argument("--ollama", metavar="NAME", help="run `ollama create NAME` (e.g. workbot-muscle)")
    ex.add_argument("--quantize", default="q4_K_M")
    bp = sub.add_parser("budget", help="print task/token/storage arithmetic (not a benchmark)")
    bp.add_argument("--families", type=int, default=500)
    bp.add_argument("--k", type=int, default=4)
    args = ap.parse_args(argv)

    if args.cmd == "budget":
        from .budget import budget
        _print(budget(args.families, k=args.k))
        return 0
    if args.cmd == "presets":
        from .easy import PRESETS
        _print(PRESETS)
        return 0
    if args.cmd == "quickstart":
        from .easy import quickstart
        try:
            _print(quickstart(args.model, download=not args.no_download, local_path=args.local_path))
        except (ValueError, RuntimeError, OSError, ImportError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        return 0
    if args.cmd == "doctor":
        from .easy import doctor
        res = doctor(load_config(args.config) if args.config else None)
        _print(res)
        return 0 if res["ready_for_real_runs"] else 1

    overrides = {"workspace": args.workspace} if args.workspace else None
    cfg = load_config(args.config, overrides)
    from .controller import Controller, ControllerError
    ctl = Controller(cfg)
    try:
        if args.cmd == "init":
            _print(ctl.init())
        elif args.cmd == "check-splits":
            issues = ctl.check_splits()
            _print({"clean": not issues, "issues": issues})
            return 1 if issues else 0
        elif args.cmd == "selftest":
            rep = ctl.selftest()
            _print({k: rep[k] for k in ("passed", "secure_sandbox", "isolation_ok", "verifier_hash", "sandbox")}
                   | {"failures": [c for c in rep["cases"] if not c["correct"]], "probe": rep["isolation_probe"]})
            return 0 if rep["passed"] else 1
        elif args.cmd == "round":
            _print(ctl.run_round(sweep=args.sweep, learning_rate=args.lr))
        elif args.cmd == "promote":
            _print(ctl.promote(args.model_id, args.reason, force=args.force))
        elif args.cmd == "rollback":
            _print(ctl.rollback(args.reason))
        elif args.cmd == "reproduce":
            res = ctl.reproduce(args.model_id)
            _print(res)
            return 0 if res["reproduced"] else 1
        elif args.cmd == "confirm-sealed":
            _print(ctl.confirm_sealed(args.model_id))
        elif args.cmd == "status":
            _print(ctl.status())
        elif args.cmd == "chat":
            res = ctl.chat(args.model_id or ctl.reg.current_model(), [args.prompt] if args.prompt else None,
                           compare_base=args.compare_base, max_new_tokens=args.max_new_tokens)
            if res is not None:
                _print(res)
        elif args.cmd == "export":
            _print(ctl.export(args.model_id or ctl.reg.current_model(), args.ollama, args.quantize))
        elif args.cmd == "manifest":
            _print(ctl.round_manifest(args.round))
        elif args.cmd == "consistency":
            res = ctl.consistency_check()
            _print(res)
            return 0 if res["consistent"] else 1
    except ControllerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        ctl.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
