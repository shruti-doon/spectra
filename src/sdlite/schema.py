"""Common episode schema shared by every dataset adapter.

Every source (SynthGUI, AndroidControl, Mind2Web) is normalised into
``Episode -> [Step] -> (screenshot, [Element], Action)`` so that the encoders,
cache, models and evaluation never need to know where data came from.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# --------------------------------------------------------------------------- #
# Unified action vocabulary
# --------------------------------------------------------------------------- #
ACTION_TYPES: list[str] = [
    "click",
    "long_press",
    "type",
    "scroll",
    "navigate_back",
    "navigate_home",
    "open_app",
    "wait",
    "select",
]
ACTION2ID = {a: i for i, a in enumerate(ACTION_TYPES)}

DEVICES: list[str] = ["phone", "web"]
DEVICE2ID = {d: i for i, d in enumerate(DEVICES)}

# Which action types exist natively on each device. Used by the per-device
# head variant (b) and by the candidate enumerator in reranking.
DEVICE_ACTIONS: dict[str, list[str]] = {
    "phone": ["click", "long_press", "type", "scroll", "navigate_back",
              "navigate_home", "open_app", "wait"],
    "web": ["click", "type", "select", "scroll"],
}

DIRECTIONS: list[str] = ["up", "down", "left", "right"]
DIR2ID = {d: i for i, d in enumerate(DIRECTIONS)}

# Arguments each action type carries.
TEXT_ACTIONS = {"type", "select", "open_app"}
DIR_ACTIONS = {"scroll"}

ROLES: list[str] = [
    "other", "button", "text", "input", "icon", "link", "image",
    "checkbox", "switch", "list_item", "select", "option", "tab",
]
ROLE2ID = {r: i for i, r in enumerate(ROLES)}


def role_id(role: str | None) -> int:
    if not role:
        return 0
    role = role.lower()
    if role in ROLE2ID:
        return ROLE2ID[role]
    # light normalisation of common class / tag names
    for key, rid in (("button", ROLE2ID["button"]), ("edit", ROLE2ID["input"]),
                     ("input", ROLE2ID["input"]), ("textarea", ROLE2ID["input"]),
                     ("image", ROLE2ID["image"]), ("img", ROLE2ID["image"]),
                     ("check", ROLE2ID["checkbox"]), ("switch", ROLE2ID["switch"]),
                     ("a", ROLE2ID["link"]), ("select", ROLE2ID["select"]),
                     ("option", ROLE2ID["option"]), ("text", ROLE2ID["text"])):
        if key == role or (len(key) > 1 and key in role):
            return rid
    return 0


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class Element:
    text: str
    bbox: list[float]          # normalised [x1, y1, x2, y2] in [0, 1]
    role: str = "other"

    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Action:
    type: str
    target: int = -1           # index into Step.elements, -1 = no element
    text: str | None = None    # typed text / selected option / app name
    direction: str | None = None

    def __post_init__(self) -> None:
        if self.type not in ACTION2ID:
            raise ValueError(f"unknown action type {self.type!r}")
        if self.direction is not None and self.direction not in DIR2ID:
            raise ValueError(f"unknown direction {self.direction!r}")

    def describe(self, elements: list[Element] | None = None) -> str:
        parts = [self.type]
        if self.target >= 0:
            label = f"#{self.target}"
            if elements is not None and self.target < len(elements):
                t = elements[self.target].text
                label += f" '{t[:30]}'" if t else f" <{elements[self.target].role}>"
            parts.append(label)
        if self.text:
            parts.append(f'"{self.text}"')
        if self.direction:
            parts.append(self.direction)
        return " ".join(parts)


@dataclass
class Step:
    screenshot: str            # path to image file (relative to dataset root)
    elements: list[Element]
    action: Action
    step_instruction: str | None = None
    is_expert: bool = True     # False for injected / erroneous actions


@dataclass
class Episode:
    episode_id: str
    device: str
    goal: str
    steps: list[Step]
    success: bool = True
    source: str = "synth"
    # Screenshot shown *after* the final action, so the last step also has a
    # next-screen label for the world model. Optional.
    final_screenshot: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Episode":
        steps = []
        for s in d["steps"]:
            steps.append(Step(
                screenshot=s["screenshot"],
                elements=[Element(**e) for e in s["elements"]],
                action=Action(**s["action"]),
                step_instruction=s.get("step_instruction"),
                is_expert=s.get("is_expert", True),
            ))
        return Episode(
            episode_id=d["episode_id"], device=d["device"], goal=d["goal"],
            steps=steps, success=d.get("success", True),
            source=d.get("source", "synth"),
            final_screenshot=d.get("final_screenshot"), meta=d.get("meta", {}),
        )


# --------------------------------------------------------------------------- #
# Text-argument candidates
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"[A-Za-z0-9@.$'\-]+")
_QUOTED = re.compile(r"['\"‘“]([^'\"’”]{1,80})['\"’”]")


def normalise_text(s: str) -> str:
    return " ".join(_WORD.findall(s.lower()))


def argument_candidates(instruction: str, element_texts: list[str],
                        max_ngram: int = 4, max_candidates: int = 64) -> list[str]:
    """Candidate strings for the text argument of type/select/open_app.

    A small model cannot generate free text, so the argument is *selected* from
    (1) quoted spans in the instruction, (2) instruction word n-grams and
    (3) visible element texts (for dropdown options / app labels).
    If the gold string is not among the candidates the step is counted as an
    argument miss -- coverage is reported, not hidden.
    """
    seen: dict[str, str] = {}

    def add(s: str) -> None:
        key = normalise_text(s)
        if key and key not in seen and len(seen) < max_candidates:
            seen[key] = s.strip()

    for m in _QUOTED.finditer(instruction):
        add(m.group(1))
    words = _WORD.findall(instruction)
    for n in range(max_ngram, 0, -1):
        for i in range(len(words) - n + 1):
            add(" ".join(words[i:i + n]))
    for t in element_texts:
        if t and len(t) <= 60:
            add(t)
    return list(seen.values())


def match_argument(gold: str | None, candidates: list[str]) -> int:
    if not gold:
        return -1
    g = normalise_text(gold)
    for i, c in enumerate(candidates):
        if normalise_text(c) == g:
            return i
    return -1
