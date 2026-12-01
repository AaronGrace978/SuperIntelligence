"""Promotion gate. Automatic promotion is disabled by default."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Decision:
    action: str  # promote | hold_for_review | reject
    checks: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"action": self.action, "checks": self.checks, "reasons": self.reasons}


def decide(dev: dict, regressions: dict[str, dict], selftest: dict | None, pcfg: dict) -> Decision:
    checks: dict[str, bool] = {}
    reasons: list[str] = []
    net = dev["wins"] - dev["losses"]
    checks["dev_net_wins"] = net >= int(pcfg["min_net_wins"])
    if not checks["dev_net_wins"]:
        reasons.append(f"dev net wins {net} < min_net_wins {pcfg['min_net_wins']}")
    checks["dev_significant"] = dev["wins"] > dev["losses"] and dev["p_value"] <= float(pcfg["alpha"])
    if not checks["dev_significant"]:
        reasons.append(f"dev paired test not significant (p={dev['p_value']:.4f}, alpha={pcfg['alpha']})")
    tol = int(pcfg["regression_tolerance"])
    for name, r in sorted(regressions.items()):
        ok = r["candidate_pass"] >= r["incumbent_pass"] - tol
        checks[f"regression:{name}"] = ok
        if not ok:
            reasons.append(f"regression suite {name}: {r['incumbent_pass']} -> {r['candidate_pass']} "
                           f"(losses {r['loss_tasks']})")
    if pcfg["require_selftest"]:
        checks["verifier_selftest"] = bool(selftest and selftest["passed"])
        if not checks["verifier_selftest"]:
            reasons.append("no passing verifier self-test for the current verifier hash")
    if pcfg["require_secure_sandbox"]:
        checks["secure_sandbox"] = bool(selftest and selftest["secure_sandbox"])
        if not checks["secure_sandbox"]:
            reasons.append("verifier sandbox is not a verified isolation boundary")
    if not all(checks.values()):
        return Decision("reject", checks, reasons)
    if pcfg["auto_promote"]:
        return Decision("promote", checks, ["all gates passed; auto_promote enabled"])
    return Decision("hold_for_review", checks, ["all gates passed; auto_promote disabled -> manual review"])
