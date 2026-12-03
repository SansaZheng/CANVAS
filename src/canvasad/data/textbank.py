"""Per-category *normality* cards.

Every entry answers one question: **what does a defect-free instance of this
object look like?**  This is the only place in CANVAS where domain knowledge is
written down, and it is deliberately knowledge a factory would already have in
its inspection SOP - never a list of the defects present in the test split, and
never anything derived from test images.  `anomaly_hints` holds *generic* defect
vocabulary for the domain (the same list is reused across all categories of a
dataset), so the card leaks no per-category test information.

The card is consumed twice:
  * as text handed to the MLLM (`ADSample.describe()`), and
  * as the prompt ensemble for the CLIP text tower in the baselines.
"""
from __future__ import annotations

from typing import Any, Dict

# generic defect vocabulary, per domain -------------------------------------
INDUSTRIAL_HINTS = ["scratch", "crack", "dent", "hole", "contamination", "stain",
                    "discoloration", "misprint", "missing part", "broken part",
                    "deformation", "misalignment"]
LOGICAL_HINTS = ["wrong number of parts", "wrong part type", "wrong colour combination",
                 "wrong position or ordering", "wrong fill level", "missing component",
                 "extra component"]
MEDICAL_HINTS = ["lesion", "tumour", "haemorrhage", "oedema", "fluid accumulation",
                 "structural distortion", "abnormal intensity region"]
VIDEO_HINTS = ["vehicle on a pedestrian walkway", "cyclist among pedestrians",
               "skateboarder", "person running abnormally", "unusual trajectory",
               "loitering", "sudden crowd dispersal"]

_MVTEC: Dict[str, str] = {
    "bottle": "the circular glass mouth of a bottle seen from directly above; a clean, "
              "unbroken annular rim of uniform width on a dark background",
    "cable": "a cross-section of a three-wire cable: exactly three insulated cores "
             "(green, blue, brown) with intact insulation, correct order and no swapped or missing wire",
    "capsule": "a smooth two-tone pharmaceutical capsule with a crisp printed code and an even, unbroken shell",
    "carpet": "a uniform woven textile with a regular, isotropic fibre pattern and no foreign objects",
    "grid": "a regular metallic wire mesh with evenly spaced square openings and unbent wires",
    "hazelnut": "a whole hazelnut with an intact brown shell and its natural, uncracked surface texture",
    "leather": "a uniform leather surface with fine, evenly distributed grain and constant colour",
    "metal_nut": "a hexagonal metal nut, flat side up, with a centred circular hole and an intact painted marker",
    "pill": "an oblong white pharmaceutical tablet with a printed 'FF' imprint and a smooth speckled surface",
    "screw": "a machine screw with an undamaged head, a straight shank and a fully formed, unworn thread and tip",
    "tile": "a glossy ceramic tile with a uniform mottled pattern and clean edges",
    "toothbrush": "the head of a toothbrush seen from above with dense, evenly cut, upright bristles",
    "transistor": "a through-hole transistor correctly seated on a board with all three legs straight and in place",
    "wood": "a planed wooden board with a continuous natural grain and no knots, holes or liquid marks",
    "zipper": "a closed fabric zipper with a regular, fully meshed row of teeth along its whole length",
}

_VISA: Dict[str, str] = {
    "candle": "four identical white candles arranged in a 2x2 grid on a dark tray, each with a centred wick and clean wax",
    "capsules": "a transparent blister sheet of identical, fully formed, evenly filled capsules",
    "cashew": "a single whole cashew nut with a smooth, unbroken, uniformly coloured surface",
    "chewinggum": "a rectangular stick of chewing gum with a flat, evenly coated surface and clean edges",
    "fryum": "a single dried snack piece with its intact moulded shape and even coating",
    "macaroni1": "four identical elbow macaroni pieces on a dark background, each intact and evenly coloured",
    "macaroni2": "four identical short pasta pieces on a dark background, each intact and evenly coloured",
    "pcb1": "a populated printed circuit board with every component present, correctly oriented and correctly soldered",
    "pcb2": "a populated printed circuit board with every component present, correctly oriented and correctly soldered",
    "pcb3": "a populated printed circuit board with every component present, correctly oriented and correctly soldered",
    "pcb4": "a populated printed circuit board with every component present, correctly oriented and correctly soldered",
    "pipe_fryum": "a single tube-shaped snack piece with an intact wall and an even surface coating",
}

_LOCO: Dict[str, str] = {
    "breakfast_box": "a compartmented breakfast tray: exactly two tangerine halves and one nectarine half on the left, "
                     "cereal and a fixed ratio of banana chips to almonds on the right",
    "juice_bottle": "a filled juice bottle whose liquid colour, fruit icon label and text label all agree "
                    "and whose fill level reaches the marked line",
    "pushpins": "a compartmented box containing exactly one pushpin per compartment",
    "screw_bag": "a transparent bag containing exactly two screws of each of two lengths plus two nuts and two washers",
    "splicing_connectors": "two cable clamps of matching size joined by a single cable of the correct colour "
                           "into the correct terminal positions",
}

_MPDD: Dict[str, str] = {
    "bracket_black": "a black-painted metal bracket with an even coating and undamaged, burr-free edges",
    "bracket_brown": "a brown metal bracket with an even coating and undamaged, burr-free edges",
    "bracket_white": "a white-painted metal bracket with an even coating and undamaged, burr-free edges",
    "connector": "a metal connector part with a complete, undeformed body and clean machined surfaces",
    "metal_plate": "a flat metal plate with a uniformly finished surface and straight, undamaged edges",
    "tubes": "metal tubes with round, undeformed openings and clean, evenly finished walls",
}

_BTAD: Dict[str, str] = {
    "01": "a textured industrial product surface photographed under fixed lighting, with a uniform pattern",
    "02": "a smooth industrial product surface photographed under fixed lighting, with constant colour",
    "03": "a machined circular industrial part photographed from above, with a complete, regular outline",
}

_MVTEC3D: Dict[str, str] = {
    "bagel": "a whole bagel with an intact ring shape and an even crust, flat on the tray",
    "cable_gland": "a moulded cable gland with a complete thread and an undeformed body",
    "carrot": "a whole carrot with a smooth, uncracked surface and its natural taper",
    "cookie": "a round cookie with a complete circular edge and an even surface relief",
    "dowel": "a cylindrical wooden dowel with a straight axis and a clean, unsplit surface",
    "foam": "a rectangular foam block with flat faces and uncut, undented edges",
    "peach": "a whole peach with a smooth, unbruised skin and its natural round shape",
    "potato": "a whole potato with an intact skin and its natural, uncut shape",
    "rope": "a braided rope lying flat, with a regular, unfrayed braid pattern",
    "tire": "a section of tire with a regular tread pattern and an undamaged sidewall",
}

_MEDICAL: Dict[str, str] = {
    "brainmri": "an axial brain MRI slice of a healthy subject: symmetric hemispheres, "
                "normal grey/white matter contrast and no focal hyper- or hypo-intense mass",
    "liverct": "an axial abdominal CT slice with homogeneous liver parenchyma of uniform attenuation "
               "and no focal lesion",
    "resc": "a retinal OCT B-scan with continuous, regularly layered retinal bands, "
            "no sub-retinal fluid pocket and no layer disruption",
    "oct2017": "a retinal OCT B-scan with continuous, regularly layered retinal bands and no fluid or deposit",
    "chestxray": "a frontal chest radiograph with clear lung fields, sharp costophrenic angles and a normal cardiac silhouette",
    "camelyon": "a histopathology tile of normal lymph-node tissue with regular cell density and no metastatic focus",
    "his": "a histopathology tile of normal tissue with regular architecture and uniform nuclear density",
}

_VIDEO: Dict[str, str] = {
    "ped2": "a fixed overhead view of a pedestrian walkway on which only people are walking",
    "ped1": "a fixed overhead view of a pedestrian walkway on which only people are walking",
    "avenue": "a fixed view of a campus avenue on which people walk normally along the path",
    "shanghaitech": "a fixed campus surveillance view on which people walk normally",
    "ucf_crime": "an untrimmed surveillance clip of an ordinary, uneventful scene",
}


_BANKS = {
    "mvtec_ad": (_MVTEC, INDUSTRIAL_HINTS),
    "visa": (_VISA, INDUSTRIAL_HINTS),
    "mvtec_loco": (_LOCO, INDUSTRIAL_HINTS + LOGICAL_HINTS),
    "mpdd": (_MPDD, INDUSTRIAL_HINTS),
    "btad": (_BTAD, INDUSTRIAL_HINTS),
    "mvtec_3d": (_MVTEC3D, INDUSTRIAL_HINTS),
    "real_iad": ({}, INDUSTRIAL_HINTS),
    "ksdd2": ({"commutator": "the flat metal surface of an electrical commutator "
                             "photographed on the production line, with a uniform "
                             "brushed finish and no crack, scratch or stain"},
              INDUSTRIAL_HINTS),
    "brainmri": (_MEDICAL, MEDICAL_HINTS),
    "liverct": (_MEDICAL, MEDICAL_HINTS),
    "resc": (_MEDICAL, MEDICAL_HINTS),
    "ped2": (_VIDEO, VIDEO_HINTS),
    "ucf_crime": (_VIDEO, VIDEO_HINTS),
}


def text_bank(dataset: str) -> Dict[str, Dict[str, Any]]:
    """`{category: {"object", "normal_desc", "anomaly_hints"}}` for one dataset."""
    descs, hints = _BANKS.get(dataset, ({}, INDUSTRIAL_HINTS))
    out: Dict[str, Dict[str, Any]] = {}
    for cat, desc in descs.items():
        out[cat] = {
            "object": cat.replace("_", " "),
            "normal_desc": desc,
            "anomaly_hints": list(hints),
        }
    return out


def default_card(dataset: str, category: str) -> Dict[str, Any]:
    """Fallback for datasets whose category list is discovered at runtime
    (Real-IAD's 30 objects, UCF-Crime's scenes): a generic but honest card."""
    bank = text_bank(dataset)
    if category in bank:
        return bank[category]
    _, hints = _BANKS.get(dataset, ({}, INDUSTRIAL_HINTS))
    obj = category.replace("_", " ")
    return {
        "object": obj,
        "normal_desc": "a defect-free {}, photographed under the same fixed set-up "
                       "as every other sample of this category".format(obj),
        "anomaly_hints": list(hints),
    }


# CLIP prompt ensembles ------------------------------------------------------
NORMAL_TEMPLATES = [
    "a photo of a {}", "a photo of a normal {}", "a photo of a flawless {}",
    "a photo of a {} without defect", "a photo of a perfect {}",
    "a cropped photo of a normal {}", "a close-up photo of a flawless {}",
    "a bright photo of a {} without damage", "a dark photo of a normal {}",
    "a blurry photo of a flawless {}", "a photo of the {} for visual inspection, it looks fine",
]
ANOMALY_TEMPLATES = [
    "a photo of a damaged {}", "a photo of a {} with defect", "a photo of a flawed {}",
    "a photo of an abnormal {}", "a photo of a broken {}",
    "a cropped photo of a damaged {}", "a close-up photo of a {} with a flaw",
    "a bright photo of a defective {}", "a dark photo of a damaged {}",
    "a blurry photo of a {} with defect", "a photo of the {} for visual inspection, it is defective",
]


# WinCLIP's compositional ensemble: state words x photo templates.
# Shared by CANVAS and by every CLIP-based baseline, so that the table compares
# methods rather than prompt engineering.
NORMAL_STATES = ["{}", "flawless {}", "perfect {}", "unblemished {}", "{} without flaw",
                 "{} without defect", "{} without damage"]
ANOMALY_STATES = ["damaged {}", "broken {}", "{} with flaw", "{} with defect",
                  "{} with damage", "abnormal {}", "defective {}"]
PHOTO_TEMPLATES = ["a cropped photo of a {}.", "a close-up photo of a {}.",
                   "a bright photo of a {}.", "a dark photo of a {}.",
                   "a blurry photo of a {}.", "a photo of a {}.",
                   "a photo of a small {}.", "a photo of a large {}.",
                   "there is a {} in the scene.", "this is a {} in the scene."]


def compositional_prompts(obj: str, anomalous: bool) -> list:
    states = ANOMALY_STATES if anomalous else NORMAL_STATES
    return [t.format(s.format(obj)) for s in states for t in PHOTO_TEMPLATES]


def simple_prompts(obj: str, anomalous: bool) -> list:
    tpl = ANOMALY_TEMPLATES if anomalous else NORMAL_TEMPLATES
    return [t.format(obj) for t in tpl]
