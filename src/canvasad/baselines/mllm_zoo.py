"""MLLM-based detectors, for the like-for-like comparison that matters most.

`AnomalyGPT` (Gu et al., AAAI 2024) pairs an LLM with an image decoder and a
learned prompt embedding, and answers in natural language.  We reproduce its
*scoring* behaviour on the shared Qwen2.5-VL reasoner: k normal reference images
are shown in-context, a prompt-embedding-free yes/no query is scored from the
answer logits, and localisation comes from a patch-memory decoder over the same
references.  This is the honest way to isolate what CANVAS's components add: the
LLM, the references and the memory are identical, only NPA and RSC differ.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..registry import BASELINES
from .common import Baseline, gaussian_blur, topk_score, upsample

FEWSHOT_Q = ("You are an industrial visual-inspection expert.\n"
             "Object: {obj}\n"
             "The first {k} image(s) are known-good examples of this object.\n"
             "Question: does the last image show a defect?\n"
             "Answer with a single word, Yes or No.")


@BASELINES.register("anomalygpt")
class AnomalyGPT(Baseline):
    key, paper, venue, year = "anomalygpt", "AnomalyGPT", "AAAI", 2024
    needs_shots = 4
    needs_mllm = True

    def __init__(self, backbone, mllm, w_decoder: float = 0.5, **kw) -> None:
        super().__init__(backbone, **kw)
        self.mllm = mllm
        self.w_decoder = w_decoder

    @torch.no_grad()
    def fit_category(self, category, support, card, calib=()):
        refs = [self._encode(c) for c in support]
        self.state[category] = {
            "bank": torch.cat([f["patches"][-1, 0].float() for f in refs], 0),
            "grid": int(refs[0]["grid"]),
            "obj": card.get("object", category),
            "shots": [np.asarray(c[0]) for c in support][:2],
        }

    @torch.no_grad()
    def predict(self, sample):
        st = self.state[sample.category]
        f = self._encode(sample.canvas)
        q = F.normalize(f["patches"][-1, 0].float(), dim=-1)
        d = 1.0 - (q @ st["bank"].t()).max(1).values
        m = gaussian_blur(upsample(d.reshape(st["grid"], st["grid"]), self.out_grid), self.blur)

        imgs = np.stack(list(st["shots"]) + [sample.canvas[0]], 0)
        o = self.mllm(imgs, FEWSHOT_Q.format(obj=st["obj"], k=len(st["shots"])), None)
        score = (1 - self.w_decoder) * o.p_anom + self.w_decoder * topk_score(m, self.top_frac)
        return {"map": m.cpu().numpy(), "score": float(score), "uid": sample.uid,
                "label": int(sample.label), "category": sample.category,
                "p_mllm": o.p_anom}
