from __future__ import annotations

from typing import List, Optional

from ai.envs.opponents.base_opponent import BaseOpponent
from game.campaign.chat import ChatRoom
from game.datatypes.command import Command
from game.datatypes.state import GameState
from llm.director import LLMDirector


class LLMOpponent(BaseOpponent):
    """将 LLMDirector 适配为 BaseOpponent 接口。"""

    def __init__(self, player_id: int, director: LLMDirector) -> None:
        super().__init__(player_id)
        self.director = director
        self._chat_room: Optional[ChatRoom] = None
        self._battle_lines: Optional[list[str]] = None

    def set_context(
        self,
        chat_room: Optional[ChatRoom],
        battle_lines: Optional[list[str]] = None,
    ) -> None:
        self._chat_room = chat_room
        self._battle_lines = battle_lines

    def reset(self) -> None:
        self.director.reset()
        self._chat_room = None
        self._battle_lines = None

    def last_decision_summary(self) -> str:
        return self.director.last_decision_summary()

    def act(self, state: GameState) -> List[Command]:
        return self.director.generate_commands(
            state,
            self.player_id,
            chat_room=self._chat_room,
            battle_lines=self._battle_lines,
        )
