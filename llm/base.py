from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

from game.campaign.chat import ChatRoom
from game.constants import max_commands
from game.datatypes.game_map import GameMap
from game.datatypes.game_obs import Observation
from game.datatypes.state import GameState

load_dotenv()

_DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
_DEFAULT_MODEL = "Qwen/Qwen3-8B"
_DEFAULT_TEMPERATURE = 0.7
_DEFAULT_MAX_TOKENS = 128


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class BaseLLMAgent:
    def __init__(
        self,
        system_prompt: str,
        model: str | None = None,
        max_tokens: int | None = None,
        player_names: dict[int, str] | None = None,
    ) -> None:
        self._system_prompt = system_prompt
        self._model = model or os.getenv("OPENAI_MODEL", _DEFAULT_MODEL)
        self._temperature = float(os.getenv("OPENAI_TEMPERATURE", _DEFAULT_TEMPERATURE))
        self._max_tokens = (
            max_tokens
            if max_tokens is not None
            else int(os.getenv("OPENAI_MAX_TOKENS", _DEFAULT_MAX_TOKENS))
        )
        self._enable_thinking = _env_bool("OPENAI_ENABLE_THINKING", False)
        self._player_names = dict(player_names) if player_names else {}
        self._last_finish_reason: str = ""
        self._last_reasoning_len: int = 0
        # OPENAI_API_KEY / OPENAI_BASE_URL：SDK 原生命名；未设 BASE_URL 时默认硅基流动
        self._client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", _DEFAULT_BASE_URL),
        )

    def _player_label(self, player_id: int) -> str:
        name = self._player_names.get(player_id)
        return f"玩家{player_id}({name})" if name else f"玩家{player_id}"

    def _call(self, user_content: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
            extra_body={"enable_thinking": self._enable_thinking},
        )
        choice = resp.choices[0]
        self._last_finish_reason = choice.finish_reason or ""
        reasoning = getattr(choice.message, "reasoning_content", None) or ""
        self._last_reasoning_len = len(reasoning)
        return choice.message.content or ""

    def _render_obs(self, obs: Observation, game_map: GameMap) -> str:
        """按玩家观测渲染战局摘要与邻接前线，严格遵守战争迷雾。"""
        own_regs = []
        enemy_counts: dict[int, int] = {}
        neutral_count = 0
        for r_obs in obs.regions[1:]:
            if r_obs is None:
                continue
            if r_obs.owner == obs.viewer_id:
                own_regs.append(r_obs)
            elif r_obs.owner == 0:
                neutral_count += 1
            else:
                enemy_counts[r_obs.owner] = enemy_counts.get(r_obs.owner, 0) + 1

        total_troops = sum(r.troops or 0 for r in own_regs)
        total_growth = sum(r.base_growth or 0 for r in own_regs)
        cmd_limit = max_commands(len(own_regs))

        dist_parts = [f"己方[{self._player_label(obs.viewer_id)}] {len(own_regs)} 省"]
        for pid in sorted(enemy_counts):
            dist_parts.append(f"{self._player_label(pid)} {enemy_counts[pid]} 省")
        dist_parts.append(f"中立 {neutral_count} 省")

        lines = [
            (
                f"回合：{obs.turn}  视角：{self._player_label(obs.viewer_id)}  "
                f"指令上限：{cmd_limit}  己方总兵力：{total_troops}  每回合增兵：+{total_growth}"
            ),
            f"势力分布：{' | '.join(dist_parts)}",
        ]

        if not own_regs:
            lines.append("己方领土：无")
            return "\n".join(lines)

        lines.append("己方领土与邻接前线：")
        for r_obs in own_regs:
            region = game_map.regions[r_obs.region_id]
            assert region is not None
            cap = "（首都）" if r_obs.is_capital else ""
            troops = r_obs.troops or 0
            sendable = max(0, troops - 1)
            growth = r_obs.base_growth or 0
            adj_parts: list[str] = []
            has_non_own_adj = False
            for adj_id in region.adjacent:
                adj_obs = obs.regions[adj_id]
                adj_reg = game_map.regions[adj_id]
                if adj_obs is None or adj_reg is None:
                    continue
                if adj_obs.owner == obs.viewer_id:
                    adj_parts.append(f"{adj_reg.name}(己方:{adj_obs.troops})")
                elif adj_obs.owner == 0:
                    has_non_own_adj = True
                    adj_parts.append(f"{adj_reg.name}(中立)")
                else:
                    has_non_own_adj = True
                    adj_parts.append(f"{adj_reg.name}({self._player_label(adj_obs.owner)})")
            zone = "前线" if has_non_own_adj else "后方"
            adj_text = ", ".join(adj_parts) if adj_parts else "无"
            lines.append(
                f"- {region.name}{cap}[{zone}] 兵力:{troops}(可派:{sendable}) 增兵:+{growth} | 邻接: {adj_text}"
            )
        return "\n".join(lines)

    def _render_state(self, state: GameState, player_id: int) -> str:
        # TODO(director): 接入 LLMDirector 后补充兵力、中立区、形势摘要等详细信息
        own, enemy = [], []
        for r in state.game_map.regions[1:]:
            if r is None:
                continue
            cap = "（首都）" if r.is_capital else ""
            if r.owner == player_id:
                own.append(r.name + cap)
            elif r.owner != 0:
                enemy.append(r.name + cap)
        return (
            f"回合：{state.turn}  "
            f"我方：{' '.join(own) or '无'}  "
            f"对方：{' '.join(enemy) or '无'}"
        )

    def _render_chat(self, chat_room: ChatRoom, player_id: int, max_turns: int = 5) -> str:
        if not chat_room._messages:
            return "(无外交记录)"
        cutoff = max(m.turn for m in chat_room._messages) - max_turns + 1
        recent = [m for m in chat_room._messages if m.turn >= cutoff]
        return "\n".join(
            f"[回合{m.turn}] {m.sender_name}{'（我）' if m.sender_id == player_id else ''}: {m.text}"
            for m in recent
        )
