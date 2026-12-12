"""Summarise a GRPO run's log: reward trend, zero-advantage fraction, KL, length, entropy."""
import json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1] if len(sys.argv) > 1 else "grpo_train_log.json"
h = [x for x in json.load(open(ROOT / name)) if "reward" in x]
if not h:
    raise SystemExit("no reward rows")

r = [x["reward"] for x in h]
z = [x.get("frac_reward_zero_std", 0.0) for x in h]
kl = [x.get("kl", 0.0) for x in h]
L = [x.get("completions/mean_length", 0.0) for x in h]
ent = [x.get("entropy", 0.0) for x in h]
n = len(h)

def block(xs, k=10):
    return statistics.mean(xs[:k]), statistics.mean(xs[-k:])

print(f"{name}: steps={n}")
print(f"  reward   mean={statistics.mean(r):.3f}  first10={block(r)[0]:.3f}  last10={block(r)[1]:.3f}  max={max(r):.2f}")
print(f"  zero-adv frac_reward_zero_std mean={statistics.mean(z):.2f}  (steps with 1.0: {sum(1 for v in z if v>=0.999)}/{n})")
print(f"  kl       mean={statistics.mean(kl):.5f}  first10={block(kl)[0]:.5f}  last10={block(kl)[1]:.5f}  max={max(kl):.5f}")
print(f"  length   mean={statistics.mean(L):.1f}  first10={block(L)[0]:.1f}  last10={block(L)[1]:.1f}")
print(f"  entropy  mean={statistics.mean(ent):.3f}  min={min(ent):.3f}")
