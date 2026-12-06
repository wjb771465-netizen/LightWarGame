from __future__ import annotations

from game.campaign.chat import ChatRoom
from game.datatypes.state import GameState
from llm.base import BaseLLMAgent


class LLMDiplomat(BaseLLMAgent):
    def __init__(
        self,
        system_prompt: str,
        model: str | None = None,
        max_tokens: int = 512,
        player_names: dict[int, str] | None = None,
    ) -> None:
        super().__init__(system_prompt, model, max_tokens=max_tokens, player_names=player_names)

    def generate_message(
        self,
        state: GameState,
        chat_room: ChatRoom,
        player_id: int,
        battle_lines: list[str] | None = None,
    ) -> str:
        obs = state.get_observation(player_id)
        state_text = self._render_obs(obs, state.game_map)
        chat_text = self._render_chat(chat_room, player_id, max_turns=3)
        report_text = "\n".join(battle_lines) if battle_lines else "（无战报）"
        user_content = (
            f"你是{self._player_label(player_id)}。\n\n"
            f"=== 近期外交记录（按时间顺序）===\n{chat_text}\n\n"
            f"=== 上回合战报 ===\n{report_text}\n\n"
            f"=== 当前战局 ===\n{state_text}\n\n"
            f"直接输出你对其他玩家说的外交消息（1-3句，符合你的角色）："
        )
        return self._call(user_content)
