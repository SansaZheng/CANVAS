"""Frozen multimodal LLM reasoner, with NPA soft tokens spliced into the prompt.

Interface kept deliberately narrow - given a canvas, a text card and K anchor
embeddings, return

  * ``p_anom``  : the model's probability that the object is anomalous, read off
    the *first answer token's* yes/no logits rather than from generated text.
    Reading logits instead of parsing "Yes, there appears to be..." removes the
    decoding noise that makes MLLM anomaly scores unusable as ranking scores -
    it is the single biggest practical difference between an MLLM that scores
    0.62 AUROC and one that scores 0.9x.
  * ``attn``    : optional (g, g) map of how much the answer token attended to
    each image patch, averaged over the last `attn_layers` layers and all heads.
  * ``text``    : optional free-form rationale, for qualitative figures only -
    it never enters any number we report.

Soft-token splicing
-------------------
Qwen2.5-VL merges image features into the token embedding sequence by matching
``input_ids == image_token_id``.  We therefore do the merge ourselves and insert
the K anchor embeddings immediately after the image block, so the LLM reads
"<image> <normality anchors> <question>".  If any of that fails on a given
transformers version, the module falls back to text-only prompting and reports
``anchors_used=False`` rather than silently pretending the anchors were there.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..utils.torch_compat import install as _install_torch_compat

_PATCHED = _install_torch_compat()   # probed no-op on a healthy torch build

YES_WORDS = ["Yes", "yes", "YES", " Yes", " yes"]
NO_WORDS = ["No", "no", "NO", " No", " no"]

QUESTION = (
    "You are an industrial visual-inspection expert.\n"
    "{card}\n"
    "The tokens marked <NORMALITY> summarise, in your own embedding space, what "
    "defect-free examples of this exact object look like under this exact "
    "imaging set-up.\n"
    "Question: does the shown object deviate from that normal appearance in a way "
    "that a quality inspector would reject?\n"
    "Answer with a single word, Yes or No."
)

#: The scoring prompt above ends with "answer in a single word", because p_anom
#: is read from the first answer token's Yes/No logits and any preamble would
#: shift which token that is.  Asking the SAME prompt for an explanation
#: therefore returns literally "No" - obedience, not a reasoning failure.  Free
#: text needs its own prompt, so `want_text` runs a second pass with this one.
REASON_QUESTION = (
    "You are an industrial visual-inspection expert.\n"
    "{card}\n"
    "The tokens marked <NORMALITY> summarise, in your own embedding space, what "
    "defect-free examples of this exact object look like under this exact "
    "imaging set-up.\n"
    "Describe what you see in the shown object, and state whether anything "
    "deviates from that normal appearance. If something does, say WHAT it is "
    "and WHERE in the image it is. Answer in two or three sentences."
)


@dataclass
class MLLMOutput:
    p_anom: float
    attn: Optional[np.ndarray] = None
    text: Optional[str] = None
    anchors_used: bool = True


class MLLMReasoner:
    """Wrapper around a frozen Qwen2.5-VL (or any AutoModelForVision2Seq)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 max_pixels: int = 401408, attn_layers: int = 4,
                 cache_dir: Optional[str] = None) -> None:
        from transformers import AutoProcessor
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as _Model
        except Exception:                                    # newer/older naming
            from transformers import AutoModelForVision2Seq as _Model
        self.device = torch.device(device)
        self.dtype = dtype
        self.attn_layers = attn_layers
        self.processor = AutoProcessor.from_pretrained(
            model_id, max_pixels=max_pixels, cache_dir=cache_dir)
        self.model = _Model.from_pretrained(
            model_id, dtype=dtype, cache_dir=cache_dir,
            attn_implementation="eager",       # needed for output_attentions
        ).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tok = self.processor.tokenizer
        self.hidden = int(self.model.config.get_text_config().hidden_size)
        cfg = self.model.config
        self.image_token_id = int(getattr(cfg, "image_token_id", None)
                                  or self.tok.convert_tokens_to_ids("<|image_pad|>"))
        self.yes_ids = sorted({i for w in YES_WORDS
                               for i in self.tok.encode(w, add_special_tokens=False)[:1]})
        self.no_ids = sorted({i for w in NO_WORDS
                              for i in self.tok.encode(w, add_special_tokens=False)[:1]})

    # ------------------------------------------------------------------
    def _build(self, images: Sequence[np.ndarray], card: str,
               template: str = QUESTION):
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": template.format(card=card)})
        msgs = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        pil = [Image.fromarray(np.ascontiguousarray(im)) for im in images]
        inp = self.processor(text=[text], images=pil, return_tensors="pt").to(self.device)
        return inp

    def _splice_anchors(self, inputs, n: int):
        """Insert `n` placeholder *text* tokens right after the image block.

        We deliberately do NOT merge the vision features ourselves and pass
        ``inputs_embeds``: Qwen2.5-VL derives 3-D mRoPE positions from
        ``input_ids``, so handing it embeddings without ids silently degrades
        the model to 1-D positions.  Instead we lengthen ``input_ids`` with
        throw-away text tokens and overwrite *their* embeddings in a hook, which
        leaves image merging, mRoPE and the attention mask entirely to
        transformers and keeps this robust across versions.
        """
        ids = inputs["input_ids"]
        img_pos = torch.nonzero(ids[0] == self.image_token_id).flatten()
        if img_pos.numel() == 0:
            return inputs, None
        pos = int(img_pos[-1].item()) + 1
        pad = int(self.tok.convert_tokens_to_ids("!") or 0)
        fill = torch.full((1, n), pad, dtype=ids.dtype, device=ids.device)
        out = dict(inputs)
        out["input_ids"] = torch.cat([ids[:, :pos], fill, ids[:, pos:]], dim=1)
        for k, val in (("attention_mask", 1), ("mm_token_type_ids", 0)):
            if k in inputs and inputs[k] is not None:
                t = inputs[k]
                add = torch.full((1, n), val, dtype=t.dtype, device=t.device)
                out[k] = torch.cat([t[:, :pos], add, t[:, pos:]], dim=1)
        return out, pos

    def _anchor_hook(self, pos: int, anchors: torch.Tensor):
        """Overwrite the placeholder rows with the NPA anchors on the way out of
        the embedding layer."""
        emb = self.model.get_input_embeddings()
        k = anchors.shape[0]

        def hook(_module, _inp, output):
            # `generate()` calls the embedding layer once per decoded token, and
            # after prefill the input is a single new token - the placeholder
            # slot is simply not in it, so pos:pos+k slices to length 0 and the
            # assignment explodes.  The anchors belong to the prompt, so splice
            # them only on the pass that actually contains the placeholder.
            if output.shape[1] < pos + k:
                return output
            output = output.clone()
            output[:, pos:pos + k, :] = anchors.to(output.dtype).unsqueeze(0)
            return output

        return emb.register_forward_hook(hook)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, canvas: np.ndarray, card: str,
                 anchors: Optional[torch.Tensor] = None,
                 want_attn: bool = False, want_text: bool = False,
                 grid: int = 16) -> MLLMOutput:
        images = [canvas[i] for i in range(canvas.shape[0])]
        inputs = self._build(images, card)
        used, handle, pos = False, None, None
        if anchors is not None:
            inputs2, pos = self._splice_anchors(inputs, anchors.shape[0])
            if pos is not None:
                inputs, used = inputs2, True
                handle = self._anchor_hook(pos, anchors)
        try:
            out = self.model(**inputs, use_cache=False, output_attentions=want_attn)
        finally:
            if handle is not None:
                handle.remove()
        img_mask = inputs["input_ids"] == self.image_token_id

        logits = out.logits[0, -1].float()
        y = torch.logsumexp(logits[self.yes_ids], 0)
        n = torch.logsumexp(logits[self.no_ids], 0)
        p = float(torch.sigmoid(y - n))

        attn_map = None
        if want_attn and getattr(out, "attentions", None):
            attn_map = self._attn_to_grid(out.attentions, img_mask, grid, len(images))

        txt = None
        if want_text:
            # second pass, with the prompt that actually asks for prose; the
            # anchors are re-spliced so the explanation is conditioned on the
            # same normality the score was
            r_inputs = self._build(images, card, template=REASON_QUESTION)
            r_pos = None
            if anchors is not None:
                r_inputs2, r_pos = self._splice_anchors(r_inputs, anchors.shape[0])
                if r_pos is not None:
                    r_inputs = r_inputs2
            h2 = self._anchor_hook(r_pos, anchors) if r_pos is not None else None
            try:
                # Greedy decoding with no stop/pad configuration made Qwen run
                # past its turn end and emit the degenerate token `addCriterion`
                # up to 14 times in a row.  That happened with the anchors OFF
                # as well, so it is a generation-config bug here, not the soft
                # tokens.  Terminate on the chat template's end-of-turn id and
                # damp repeats.
                eos = [self.tok.eos_token_id]
                for t in ("<|im_end|>", "<|endoftext|>"):
                    i = self.tok.convert_tokens_to_ids(t)
                    if isinstance(i, int) and i >= 0:
                        eos.append(i)
                gen = self.model.generate(
                    **r_inputs, max_new_tokens=160, do_sample=False,
                    repetition_penalty=1.05,
                    eos_token_id=sorted(set(x for x in eos if x is not None)),
                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            finally:
                if h2 is not None:
                    h2.remove()
            txt = self.tok.decode(gen[0, r_inputs["input_ids"].shape[1]:],
                                  skip_special_tokens=True).strip()
        return MLLMOutput(p_anom=p, attn=attn_map, text=txt, anchors_used=used)

    def _attn_to_grid(self, attentions, img_mask: torch.Tensor, grid: int,
                      n_views: int) -> Optional[np.ndarray]:
        idx = torch.nonzero(img_mask[0]).flatten()
        if idx.numel() == 0:
            return None
        layers = attentions[-self.attn_layers:]
        a = torch.stack([l[0, :, -1, :].mean(0) for l in layers]).mean(0)   # (T,)
        v = a[idx].float()
        per = v.numel() // max(n_views, 1)
        v = v[:per]                                    # first panel carries the RGB view
        g = int(np.sqrt(per))
        if g * g != per:
            return None
        m = v.reshape(1, 1, g, g)
        m = F.interpolate(m, size=(grid, grid), mode="bilinear", align_corners=False)
        m = m[0, 0]
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        return m.cpu().numpy()
