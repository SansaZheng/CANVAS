from .common import Baseline                    # noqa: F401
from . import clip_zoo, patchcore, mllm_zoo     # noqa: F401
try:                                            # needs `segment_anything`
    from . import univad_sam                    # noqa: F401
except Exception:                               # pragma: no cover - optional dep
    pass
from ..registry import BASELINES                # noqa: F401
