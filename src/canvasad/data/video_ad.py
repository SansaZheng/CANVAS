"""Video benchmarks: UCSD Ped2 (frame folders) and UCF-Crime (untrimmed videos).

Both are evaluated *per frame*, so a clip is scored and the score is broadcast
back over the frames it covers, with overlapping clips averaged.  The stride is
therefore part of the protocol, not a free hyper-parameter: `stride == clip_len`
gives the standard non-overlapping evaluation used by the published numbers.

UCF-Crime frames come from the MP4s via decord/PyAV when available; if you have
already dumped frames to `<root>/frames/<video_id>/*.jpg`, that path is used
instead and no video decoder is required.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..registry import DATASETS
from .base import VIDEO, ADDataset, ADSample
from .image_ad import IMG_EXT, _list_images
from .render import build_renderer

VID_EXT = (".mp4", ".avi", ".mkv", ".mov")


def _read_frames(paths: Sequence[str], size: int = 256) -> np.ndarray:
    out = [np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR))
           for p in paths]
    return np.stack(out) if out else np.zeros((0, size, size, 3), np.uint8)


def _decode(video_path: str, indices: Sequence[int], size: int = 256) -> np.ndarray:
    """Decode selected frame indices; prefers decord, falls back to PyAV."""
    try:
        import decord  # type: ignore

        vr = decord.VideoReader(video_path, width=size, height=size)
        return vr.get_batch(list(indices)).asnumpy()
    except Exception:
        pass
    import av  # type: ignore

    want, out, i = set(int(x) for x in indices), {}, 0
    with av.open(video_path) as container:
        for frame in container.decode(video=0):
            if i in want:
                out[i] = np.asarray(frame.to_image().resize((size, size), Image.BILINEAR))
            i += 1
            if len(out) == len(want):
                break
    return np.stack([out[j] for j in sorted(out)]) if out else np.zeros((0, size, size, 3), np.uint8)


class _VideoBase(ADDataset):
    modality = VIDEO

    def __init__(
        self,
        root: str,
        *,
        split: str = "test",
        clip_len: int = 16,
        stride: Optional[int] = None,
        frame_size: int = 256,
        canvas_size: int = 448,
        text_bank: Optional[Dict[str, Dict[str, Any]]] = None,
        categories: Optional[Sequence[str]] = None,
        **_ignored: Any,
    ) -> None:
        self.root = os.path.expanduser(root)
        self.split = split
        self.clip_len = clip_len
        self.stride = stride or clip_len
        self.frame_size = frame_size
        self.text_bank = text_bank or {}
        self.renderer = build_renderer(VIDEO, canvas_size)
        self.videos = self._index_videos()
        self.clips = self._index_clips()
        found = sorted({v["category"] for v in self.videos}) or ["scene"]
        self.categories = [c for c in (categories or found) if c in found] or found
        self._train_vids: Optional[List[Dict[str, Any]]] = None

    # -- few-shot support ------------------------------------------------
    def _train_videos(self) -> List[Dict[str, Any]]:
        """Index the *train* split lazily, whatever split this object is.

        `normal_pool` must never return clips from the test split: on Ped2 the
        normal test clips are the negative half of the evaluation set, so using
        them as the k-shot support would be straightforward leakage."""
        if self._train_vids is None:
            keep = self.split
            try:
                self.split = "train"
                self._train_vids = self._index_videos()
            finally:
                self.split = keep
        return self._train_vids

    def normal_pool(self, category: str) -> List[str]:
        return ["train::{}".format(v["id"]) for v in self._train_videos()
                if v["category"] == category]

    def canvas_for_pool(self, ident: str) -> np.ndarray:
        """Render one support clip, taken from the middle of a train video."""
        vid = ident.split("::", 1)[-1]
        v = next(x for x in self._train_videos() if x["id"] == vid)
        start = max((int(v["n_frames"]) - self.clip_len) // 2, 0)
        canvas, _, _ = self.renderer({"frames": self._load_clip(v, start)})
        return canvas

    def _index_videos(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _load_clip(self, video: Dict[str, Any], start: int) -> np.ndarray:
        raise NotImplementedError

    def _index_clips(self) -> List[Tuple[int, int]]:
        clips = []
        for vi, v in enumerate(self.videos):
            n = int(v["n_frames"])
            if n <= 0:
                continue
            last = max(n - self.clip_len, 0)
            for s in range(0, last + 1, self.stride):
                clips.append((vi, s))
        return clips

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> ADSample:
        vi, start = self.clips[idx]
        v = self.videos[vi]
        end = min(start + self.clip_len, int(v["n_frames"]))
        frames = self._load_clip(v, start)
        canvas, extra, loc = self.renderer({"frames": frames})

        gt = v.get("frame_gt")
        mask = None
        if gt is not None:
            mask = np.asarray(gt[start:end], dtype=np.uint8)
        label = int(mask.max()) if mask is not None and mask.size else int(v["label"])

        text = dict(self.text_bank.get(v["category"], {}))
        text.setdefault("object", v["category"].replace("_", " "))
        text.update(extra)

        return ADSample(
            uid="{}/{}/{:06d}".format(self.name, v["id"], start),
            modality=VIDEO,
            dataset=self.name,
            category=v["category"],
            canvas=canvas,
            text=text,
            raw={"frames": frames},
            label=label,
            mask=mask,
            meta={"video_id": v["id"], "start": start, "end": end,
                  "n_frames": int(v["n_frames"]), "locators": loc},
        )


@DATASETS.register("ped2")
class Ped2Dataset(_VideoBase):
    """UCSD Ped2: `<root>/{Train,Test}/Test001/*.tif` with `Test001_gt/` masks.

    Frame-level ground truth is derived from the per-frame pixel masks shipped
    with the dataset (a frame is anomalous iff its mask is non-empty), which
    matches the frame-AUC protocol every paper on this benchmark reports.
    """

    name = "ped2"

    def _index_videos(self) -> List[Dict[str, Any]]:
        sub = "Test" if self.split == "test" else "Train"
        d = os.path.join(self.root, sub)
        if not os.path.isdir(d):
            return []
        out = []
        for clip in sorted(os.listdir(d)):
            cdir = os.path.join(d, clip)
            if clip.endswith("_gt") or not os.path.isdir(cdir):
                continue
            frames = _list_images(cdir)
            if not frames:
                continue
            gtdir = cdir + "_gt"
            if os.path.isdir(gtdir):
                gts = _list_images(gtdir)
                fg = np.array([int(np.asarray(Image.open(p).convert("L")).max() > 0)
                               for p in gts], dtype=np.uint8)
                if len(fg) < len(frames):  # pad: unannotated tail frames are normal
                    fg = np.pad(fg, (0, len(frames) - len(fg)))
            else:
                fg = np.zeros(len(frames), dtype=np.uint8)
            out.append({"id": clip, "category": "pedestrian_walkway", "frames": frames,
                        "n_frames": len(frames), "label": int(fg.max(initial=0)),
                        "frame_gt": fg})
        return out

    def _load_clip(self, video, start):
        end = min(start + self.clip_len, video["n_frames"])
        return _read_frames(video["frames"][start:end], self.frame_size)


@DATASETS.register("ucf_crime")
class UCFCrimeDataset(_VideoBase):
    """UCF-Crime: 1900 untrimmed real surveillance videos, 13 anomaly types.

    Frame-level ground truth for the 290 test videos comes from
    `Temporal_Anomaly_Annotation_for_Testing_Videos.txt`, whose rows are
    `name  class  s1 e1 s2 e2` with -1 marking an unused interval.
    """

    name = "ucf_crime"

    def __init__(self, root: str, ann: str = "Temporal_Anomaly_Annotation_for_Testing_Videos.txt",
                 **kw: Any) -> None:
        self.ann_path = os.path.join(os.path.expanduser(root), ann)
        super().__init__(root, **kw)

    def _annotations(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if not os.path.exists(self.ann_path):
            return out
        with open(self.ann_path, encoding="utf-8") as fh:
            for line in fh:
                p = line.split()
                if len(p) < 6:
                    continue
                spans = [(int(p[2]), int(p[3])), (int(p[4]), int(p[5]))]
                out[os.path.splitext(p[0])[0]] = {
                    "class": p[1],
                    "spans": [(a, b) for a, b in spans if a >= 0 and b >= 0],
                }
        return out

    def _index_videos(self) -> List[Dict[str, Any]]:
        ann = self._annotations()
        frame_root = os.path.join(self.root, "frames")
        out: List[Dict[str, Any]] = []

        def add(vid: str, n_frames: int, frames: Optional[List[str]], path: Optional[str]) -> None:
            a = ann.get(vid, {})
            gt = np.zeros(n_frames, dtype=np.uint8)
            for s, e in a.get("spans", []):
                gt[max(s, 0):min(e, n_frames)] = 1
            cls = a.get("class", "Normal")
            out.append({"id": vid, "category": cls, "frames": frames, "path": path,
                        "n_frames": n_frames, "label": int(gt.max(initial=0)),
                        "frame_gt": gt})

        if os.path.isdir(frame_root):                       # pre-dumped frames
            for vid in sorted(os.listdir(frame_root)):
                fr = _list_images(os.path.join(frame_root, vid))
                if fr:
                    add(vid, len(fr), fr, None)
            return out

        for dirpath, _dirs, files in os.walk(self.root):    # raw mp4s
            for f in sorted(files):
                if not f.endswith(VID_EXT):
                    continue
                vid = os.path.splitext(f)[0]
                path = os.path.join(dirpath, f)
                n = self._probe(path)
                if n:
                    add(vid, n, None, path)
        return out

    @staticmethod
    def _probe(path: str) -> int:
        try:
            import decord  # type: ignore

            return len(decord.VideoReader(path))
        except Exception:
            pass
        try:
            import av  # type: ignore

            with av.open(path) as c:
                s = c.streams.video[0]
                if s.frames:
                    return int(s.frames)
                return int(float(s.duration * s.time_base) * float(s.average_rate))
        except Exception:
            return 0

    def _load_clip(self, video, start):
        end = min(start + self.clip_len, video["n_frames"])
        if video["frames"] is not None:
            return _read_frames(video["frames"][start:end], self.frame_size)
        return _decode(video["path"], range(start, end), self.frame_size)
