from __future__ import annotations

from pathlib import Path

_DIR = Path(__file__).parent

_PERSONA_NAMES: dict[str, str] = {
    "aggressive": "霸王",
    "default": "谋士",
    "queen": "Vivian",
}


def get_persona_name(persona: str) -> str:
    return _PERSONA_NAMES.get(persona, persona)


def build_diplomat_system_prompt(persona: str = "default") -> str:
    return _build_prompt("diplomat.txt", persona)


def build_director_system_prompt(persona: str = "default") -> str:
    return _build_prompt("director.txt", persona)


def _build_prompt(template_name: str, persona: str) -> str:
    template = (_DIR / template_name).read_text(encoding="utf-8")
    persona_text = (_DIR / "personas" / f"{persona}.txt").read_text(encoding="utf-8")
    return template.format(persona=persona_text.strip())
