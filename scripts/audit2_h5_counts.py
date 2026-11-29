"""H5 count exactness per text path at width 16 (one window): python scripts/audit2_h5_counts.py runs/C-main/step_0018000.pt runs/C-struct/step_0018000.pt ...

Explain-me: samples 16x16 windows from each checkpoint (EMA weights, w=5, 50 DDIM steps, planner OFF: the raw model) for captions asking for
one / two pipes and one / two enemies, 40 seeds each, and reports the share of windows whose raw count equals the request.  Higher = the text
path carries the quantity better.  In/Out: checkpoints -> reports/audit2/h5_counts.json.  Previous: eval/generate.py.  Next: MODEL_RCA.md."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from text2mario.eval.generate import load_ema_conditional, sample_conditional  # noqa: E402
from text2mario.generate.adherence import anchors  # noqa: E402

ASKS = {"full floor. one pipe.": ("pipe", 1), "full floor. two pipes.": ("pipe", 2), "full floor. one enemy.": ("enemy", 1),
        "full floor. two enemies.": ("enemy", 2), "full floor. a few enemies.": ("enemy", 3)}
N = 40


def main():
    out = {}
    for ck in sys.argv[1:]:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        unet, sched, cond, cfg, _ = load_ema_conditional(ck, dev)
        res = {}
        for cap, (topic, want) in ASKS.items():
            grids = sample_conditional(unet, sched, cond, [cap] * N, 5.0, list(range(1000, 1000 + N)), steps=50, device=dev)
            c = [len(anchors(np.asarray(g))[topic]) for g in grids]
            ok = [(x == want) if want < 3 else (3 <= x <= 4) for x in c]
            res[cap] = {"exact": float(np.mean(ok)), "mean": float(np.mean(c))}
        out[ck] = res
        print(ck, {k: round(v["exact"], 2) for k, v in res.items()}, "mean exact", round(float(np.mean([v["exact"] for v in res.values()])), 3))
    (ROOT / "reports/audit2/h5_counts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
