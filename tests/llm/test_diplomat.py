import unittest
from unittest.mock import MagicMock, patch

from game.campaign.chat import ChatRoom
from llm.diplomat import LLMDiplomat
from llm.prompts import build_diplomat_system_prompt, build_director_system_prompt
from tests.helpers import map_with_regions
from game.datatypes.state import GameState
from game.datatypes.game_map import Region


def _make_state() -> GameState:
    r1 = Region("北京", [], 5)
    r1.owner = 1
    r1.troops = 50
    r1.is_capital = True
    r2 = Region("上海", [], 3)
    r2.owner = 2
    r2.troops = 30
    r3 = Region("天津", [], 2)
    r3.owner = 0
    r3.troops = 10
    m = map_with_regions([None, r1, r2, r3])
    state = GameState(m, num_players=2, turn=5)
    return state


def _make_diplomat(response: str = "局势有趣") -> LLMDiplomat:
    with patch("llm.base.OpenAI"):
        d = LLMDiplomat(system_prompt="test")
    d._call = MagicMock(return_value=response)
    return d


class TestPromptBuilder(unittest.TestCase):
    def test_default_persona_in_output(self):
        result = build_diplomat_system_prompt("default")
        self.assertIn("沉着", result)

    def test_aggressive_persona_in_output(self):
        result = build_diplomat_system_prompt("aggressive")
        self.assertIn("军阀", result)

    def test_template_slot_filled(self):
        result = build_diplomat_system_prompt("default")
        self.assertNotIn("{persona}", result)

    def test_unknown_persona_raises(self):
        with self.assertRaises(FileNotFoundError):
            build_diplomat_system_prompt("nonexistent_xyz")

    def test_director_prompt_fills_persona(self):
        result = build_director_system_prompt("aggressive")
        self.assertIn("军阀", result)
        self.assertNotIn("{persona}", result)
        self.assertIn("JSON", result)


class TestLLMDiplomat(unittest.TestCase):
    def test_generate_message_returns_api_response(self):
        d = _make_diplomat("你已无路可退")
        state = _make_state()
        result = d.generate_message(state, ChatRoom(), 1)
        self.assertEqual(result, "你已无路可退")

    def test_generate_message_calls_call_once(self):
        d = _make_diplomat()
        d.generate_message(_make_state(), ChatRoom(), 1)
        d._call.assert_called_once()

    def test_user_prompt_contains_turn(self):
        d = _make_diplomat()
        d.generate_message(_make_state(), ChatRoom(), 1)
        user_prompt = d._call.call_args[0][0]
        self.assertIn("回合", user_prompt)

    def test_user_prompt_contains_chat_history(self):
        d = _make_diplomat()
        room = ChatRoom()
        from game.campaign.chat import ChatMessage
        room.add_message(ChatMessage(2, "玩家2", "你好弱", 4))
        d.generate_message(_make_state(), room, 1)
        user_prompt = d._call.call_args[0][0]
        self.assertIn("你好弱", user_prompt)

    def test_render_state_classifies_regions(self):
        d = _make_diplomat()
        state = _make_state()
        text = d._render_state(state, 1)
        self.assertIn("北京", text)
        self.assertIn("上海", text)

    def test_render_obs_respects_fog_of_war(self):
        r1 = Region("北京", [2, 3], 5)
        r1.owner = 1
        r1.troops = 50
        r1.is_capital = True
        r2 = Region("上海", [1], 3)
        r2.owner = 2
        r2.troops = 999
        r3 = Region("天津", [1], 2)
        r3.owner = 0
        r3.troops = 123
        m = map_with_regions([None, r1, r2, r3])
        state = GameState(m, num_players=2, turn=5)
        obs = state.get_observation(1)

        d = _make_diplomat()
        text = d._render_obs(obs, m)

        self.assertIn("回合：5", text)
        self.assertIn("视角：玩家1", text)
        self.assertIn("北京（首都）[前线]", text)
        self.assertIn("兵力:50(可派:49)", text)
        self.assertIn("上海(玩家2)", text)
        self.assertIn("天津(中立)", text)
        self.assertNotIn("999", text)
        self.assertNotIn("123", text)

    def test_render_obs_tags_rear_and_player_nicknames(self):
        r1 = Region("北京", [2], 5)
        r1.owner, r1.troops = 1, 40
        r2 = Region("河北", [1, 3], 3)
        r2.owner, r2.troops = 1, 25
        r3 = Region("山东", [2], 3)
        r3.owner, r3.troops = 2, 15
        m = map_with_regions([None, r1, r2, r3])
        obs = GameState(m, num_players=2, turn=2).get_observation(1)

        with patch("llm.base.OpenAI"):
            d = LLMDiplomat(system_prompt="test", player_names={1: "霸王", 2: "谋士"})
        self.assertEqual(d._max_tokens, 512)
        text = d._render_obs(obs, m)

        self.assertIn("视角：玩家1(霸王)", text)
        self.assertIn("北京[后方]", text)
        self.assertIn("河北[前线]", text)
        self.assertIn("山东(玩家2(谋士))", text)

    def test_render_obs_shows_own_adjacent_troops(self):
        r1 = Region("北京", [2], 5)
        r1.owner = 1
        r1.troops = 40
        r2 = Region("河北", [1], 3)
        r2.owner = 1
        r2.troops = 25
        m = map_with_regions([None, r1, r2])
        state = GameState(m, num_players=2, turn=2)
        obs = state.get_observation(1)

        d = _make_diplomat()
        text = d._render_obs(obs, m)

        self.assertIn("河北(己方:25)", text)
        self.assertIn("己方总兵力：65", text)
