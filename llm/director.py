from __future__ import annotations

import json
import re
from typing import Any

from game.campaign.chat import ChatRoom
from game.constants import max_commands
from game.datatypes.command import Command
from game.datatypes.game_map import GameMap
from game.datatypes.game_obs import Observation
from game.datatypes.state import GameState
from llm.diplomat import LLMDiplomat

_SUFFIX_RE = re.compile(r"(壮族自治区|回族自治区|维吾尔自治区|特别行政区|自治区|省|市)$")


def _normalize_name(name: str) -> str:
    return _SUFFIX_RE.sub("", name.strip())


def _extract_json(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    for candidate in (text, _slice_braces(text)):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _slice_braces(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    return text[start : end + 1]


class LLMDirector(LLMDiplomat):
    def __init__(
        self,
        system_prompt: str,
        model: str | None = None,
        max_tokens: int = 1536,
        player_names: dict[int, str] | None = None,
    ) -> None:
        super().__init__(system_prompt, model, max_tokens=max_tokens, player_names=player_names)
        self._last_plan: str = ""
        self._last_decision_summary: str = ""

    def reset(self) -> None:
        self._last_plan = ""
        self._last_decision_summary = ""

    def last_decision_summary(self) -> str:
        return self._last_decision_summary

    def get_directive(self, state: GameState, player_id: int):
        raise NotImplementedError

    def generate_commands(
        self,
        state: GameState,
        player_id: int,
        chat_room: ChatRoom | None = None,
        battle_lines: list[str] | None = None,
    ) -> list[Command]:
        if player_id not in state.active_players:
            return []

        obs = state.get_observation(player_id)
        user_content = self._build_user_prompt(obs, state.game_map, player_id, chat_room, battle_lines)
        payload, last_raw = self._call_for_json(user_content)
        if payload is None:
            preview = " ".join(last_raw.split())[:80]
            self._last_decision_summary = (
                f'status=parse_failed finish={self._last_finish_reason} '
                f'reasoning_len={self._last_reasoning_len} raw="{preview}"'
            )
            return []

        plan = payload.get("plan")
        plan_str = plan.strip() if isinstance(plan, str) else ""
        if plan_str:
            self._last_plan = plan_str

        raw_cmds = payload.get("commands")
        cmds = self._parse_commands(raw_cmds, obs, state.game_map, player_id)
        raw_count = len(raw_cmds) if isinstance(raw_cmds, list) else 0
        if not raw_count:
            status = "empty_plan"
        elif not cmds:
            status = "filtered_all"
        else:
            status = "ok"
        self._last_decision_summary = (
            f'status={status} cmds={len(cmds)}/{raw_count} plan="{plan_str}"'
        )
        return cmds

    def _build_user_prompt(
        self,
        obs: Observation,
        game_map: GameMap,
        player_id: int,
        chat_room: ChatRoom | None,
        battle_lines: list[str] | None,
    ) -> str:
        report_text = "\n".join(battle_lines) if battle_lines else "（无战报）"
        state_text = self._render_obs(obs, game_map)
        chat_text = self._render_chat(chat_room, player_id) if chat_room is not None else "(无外交记录)"
        sections = [
            f"你是{self._player_label(player_id)}。",
            f"=== 近期外交记录（按时间顺序） ===\n{chat_text}",
        ]
        if self._last_plan:
            sections.append(f"=== 上回合战略意图 ===\n{self._last_plan}")
        sections.extend([
            f"=== 上回合战报 ===\n{report_text}",
            f"=== 当前战局（玩家视角） ===\n{state_text}",
            "请输出本回合决策 JSON：",
        ])
        return "\n\n".join(sections)

    def _call_for_json(self, user_content: str) -> tuple[dict[str, Any] | None, str]:
        raw = self._call(user_content)
        parsed = _extract_json(raw)
        if parsed is not None:
            return parsed, raw
        retry_prompt = f"{user_content}\n\n注意：上一次输出不是合法 JSON，请只输出一个合法的 JSON 对象。"
        retry_raw = self._call(retry_prompt)
        return _extract_json(retry_raw), retry_raw

    def _parse_commands(
        self,
        raw_cmds: Any,
        obs: Observation,
        game_map: GameMap,
        player_id: int,
    ) -> list[Command]:
        if not isinstance(raw_cmds, list):
            return []

        exact_map: dict[str, int] = {}
        norm_map: dict[str, int] = {}
        remaining_sendable: dict[int, int] = {}
        for r_obs in obs.regions[1:]:
            if r_obs is None:
                continue
            reg = game_map.regions[r_obs.region_id]
            if reg is None:
                continue
            exact_map[reg.name] = r_obs.region_id
            norm_map[_normalize_name(reg.name)] = r_obs.region_id
            if r_obs.owner == player_id:
                remaining_sendable[r_obs.region_id] = max(0, (r_obs.troops or 0) - 1)

        limit = max_commands(len(remaining_sendable))
        commands: list[Command] = []
        for item in raw_cmds:
            if len(commands) >= limit:
                break
            cmd = self._parse_single_command(item, exact_map, norm_map, remaining_sendable, game_map, player_id)
            if cmd is not None:
                remaining_sendable[cmd.source] -= cmd.troops
                commands.append(cmd)
        return commands

    def _parse_single_command(
        self,
        item: Any,
        exact_map: dict[str, int],
        norm_map: dict[str, int],
        remaining_sendable: dict[int, int],
        game_map: GameMap,
        player_id: int,
    ) -> Command | None:
        if not isinstance(item, dict):
            return None
        src_name = item.get("from")
        tgt_name = item.get("to")
        if not isinstance(src_name, str) or not isinstance(tgt_name, str):
            return None

        src_id = self._resolve_region(src_name, exact_map, norm_map)
        tgt_id = self._resolve_region(tgt_name, exact_map, norm_map)
        if src_id is None or tgt_id is None or src_id == tgt_id:
            return None
        avail = remaining_sendable.get(src_id, 0)
        if avail <= 0 or not game_map.are_adjacent(src_id, tgt_id):
            return None

        troops = self._compute_troops(item, avail)
        if troops <= 0:
            return None
        return Command(src_id, tgt_id, min(troops, avail), player_id)

    @staticmethod
    def _resolve_region(
        name: str,
        exact_map: dict[str, int],
        norm_map: dict[str, int],
    ) -> int | None:
        key = name.strip()
        return exact_map.get(key) or norm_map.get(_normalize_name(key))

    @staticmethod
    def _compute_troops(item: dict[str, Any], avail: int) -> int:
        if "ratio" in item and item["ratio"] is not None:
            try:
                ratio = float(item["ratio"])
            except (TypeError, ValueError):
                return 0
            if ratio <= 0:
                return 0
            ratio = min(1.0, ratio)
            return max(1, int(avail * ratio))
        if "troops" in item and item["troops"] is not None:
            try:
                return int(item["troops"])
            except (TypeError, ValueError):
                return 0
        return 0
