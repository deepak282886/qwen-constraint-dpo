"""Diagnose GRPO attempt 1 from its training log: reward variance, zero-signal steps, KL, length."""
import json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
h = [x for x in json.load(open(ROOT / "grpo_train_log.json")) if "reward" in x]

r = [x["reward"] for x in h]
sd = [x.get("reward_std", 0.0) for x in h]
z = [x.get("frac_reward_zero_std", 0.0) for x in h]
kl = [x.get("kl", 0.0) for x in h]
L = [x.get("completions/mean_length", 0.0) for x in h]
clip = [x.get("completions/clipped_ratio", 0.0) for x in h]

allpass = sum(1 for x in h if x["reward"] >= 0.999 and x.get("reward_std", 1) == 0)
allfail = sum(1 for x in h if x["reward"] <= 0.001 and x.get("reward_std", 1) == 0)

print(f"steps={len(h)}")
print(f"reward mean={statistics.mean(r):.3f} first10={statistics.mean(r[:10]):.3f} last10={statistics.mean(r[-10:]):.3f}")
print(f"reward_std mean={statistics.mean(sd):.3f} | steps with std==0: {sum(1 for s in sd if s==0)} "
      f"({100*sum(1 for s in sd if s==0)/len(sd):.0f}%) | frac_reward_zero_std mean={statistics.mean(z):.2f}")
print(f"  of the zero-variance steps: all-pass={allpass}, all-fail={allfail}")
print(f"kl mean={statistics.mean(kl):.5f} first10={statistics.mean(kl[:10]):.5f} last10={statistics.mean(kl[-10:]):.5f} max={max(kl):.5f}")
print(f"length mean={statistics.mean(L):.1f} first10={statistics.mean(L[:10]):.1f} last10={statistics.mean(L[-10:]):.1f}")
print(f"clipped completions mean fraction={statistics.mean(clip):.3f}")
print(f"unique reward values: {sorted(set(round(x['reward'], 3) for x in h))[:12]}")
