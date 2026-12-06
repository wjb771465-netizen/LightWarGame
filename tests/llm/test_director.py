import json
import unittest
from unittest.mock import MagicMock, patch

from game.campaign.chat import ChatMessage, ChatRoom
from game.datatypes.game_map import Region
from game.datatypes.state import GameState
from llm.director import LLMDirector
from tests.helpers import map_with_regions


def _make_state() -> GameState:
    r1 = Region("北京", [2, 3], 8)
    r1.owner = 1
    r1.troops = 51
    r1.is_capital = True
    r2 = Region("天津", [1, 3, 4], 5)
    r2.owner = 1
    r2.troops = 21
    r3 = Region("河北", [1, 2, 4], 4)
    r3.owner = 2
    r3.troops = 88
    r4 = Region("山东", [2, 3], 4)
    r4.owner = 0
    r4.troops = 44
    m = map_with_regions([None, r1, r2, r3, r4])
    return GameState(m, num_players=2, turn=3)


def _make_director(response: str | list[str] = "{}") -> LLMDirector:
    with patch("llm.base.OpenAI"):
        d = LLMDirector(system_prompt="test")
    if isinstance(response, list):
        d._call = MagicMock(side_effect=response)
    else:
        d._call = MagicMock(return_value=response)
    return d


class TestLLMDirector(unittest.TestCase):
    def test_default_max_tokens_is_1536(self):
        with patch("llm.base.OpenAI"):
            d = LLMDirector(system_prompt="test")
        self.assertEqual(d._max_tokens, 1536)

    def test_parse_ratio_commands(self):
        resp = json.dumps({
            "plan": "进攻河北",
            "commands": [{"from": "北京", "to": "河北", "ratio": 0.5}],
        })
        d = _make_director(resp)
        cmds = d.generate_commands(_make_state(), 1)
        self.assertEqual(len(cmds), 1)
        self.assertEqual((cmds[0].source, cmds[0].target, cmds[0].troops, cmds[0].player), (1, 3, 25, 1))
        self.assertEqual(d._last_plan, "进攻河北")

    def test_extracts_json_from_markdown_fence(self):
        resp = "思考过程...\n```json\n{\"plan\": \"扩张\", \"commands\": [{\"from\": \"天津\", \"to\": \"山东\", \"ratio\": 1.0}]}\n```"
        d = _make_director(resp)
        cmds = d.generate_commands(_make_state(), 1)
        self.assertEqual(len(cmds), 1)
        self.assertEqual((cmds[0].source, cmds[0].target, cmds[0].troops), (2, 4, 20))

    def test_fuzzy_region_name_matching(self):
        resp = json.dumps({
            "commands": [{"from": "北京市", "to": "河北省", "troops": 10}],
        })
        d = _make_director(resp)
        cmds = d.generate_commands(_make_state(), 1)
        self.assertEqual(len(cmds), 1)
        self.assertEqual((cmds[0].source, cmds[0].target, cmds[0].troops), (1, 3, 10))

    def test_filters_invalid_and_caps_same_source_troops(self):
        # 北京可派 50 兵；第一条派 40 后仅剩 10 可派，第二条要求 30 应被裁剪为 10
        # 加上多条非法指令应被过滤；玩家有 2 省 -> max_commands(2) == 1，验证用 4 省或放宽
        r1 = Region("北京", [2, 3], 8)
        r1.owner, r1.troops = 1, 51
        r2 = Region("天津", [1, 3], 5)
        r2.owner, r2.troops = 1, 11
        r3 = Region("河北", [1, 2], 4)
        r3.owner, r3.troops = 2, 30
        r4 = Region("山西", [1], 4)
        r4.owner, r4.troops = 1, 10
        r5 = Region("河南", [1], 4)
        r5.owner, r5.troops = 1, 10
        state = GameState(map_with_regions([None, r1, r2, r3, r4, r5]), num_players=2, turn=2)  # 4 省 -> 上限 2

        resp = json.dumps({
            "commands": [
                {"from": "河北", "to": "北京", "ratio": 0.5},      # 非己方出发地
                {"from": "天津", "to": "山西", "ratio": 0.5},      # 不邻接
                {"from": "不存在", "to": "河北", "ratio": 0.5},    # 未知省名
                {"from": "北京", "to": "河北", "troops": 40},      # 合法：40
                {"from": "北京", "to": "天津", "troops": 30},      # 同源裁剪：剩 10
                {"from": "天津", "to": "河北", "troops": 5},       # 超过指令上限 2
            ]
        })
        d = _make_director(resp)
        cmds = d.generate_commands(state, 1)
        self.assertEqual(len(cmds), 2)
        self.assertEqual((cmds[0].source, cmds[0].target, cmds[0].troops), (1, 3, 40))
        self.assertEqual((cmds[1].source, cmds[1].target, cmds[1].troops), (1, 2, 10))

    def test_retries_once_on_invalid_json_then_succeeds(self):
        valid = json.dumps({"commands": [{"from": "北京", "to": "河北", "ratio": 0.2}]})
        d = _make_director(["not json at all", valid])
        cmds = d.generate_commands(_make_state(), 1)
        self.assertEqual(d._call.call_count, 2)
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0].troops, 10)

    def test_returns_empty_after_two_invalid_responses(self):
        d = _make_director(["bad1", "bad2"])
        d._last_finish_reason = "length"
        d._last_reasoning_len = 900
        cmds = d.generate_commands(_make_state(), 1)
        self.assertEqual(d._call.call_count, 2)
        self.assertEqual(cmds, [])
        summary = d.last_decision_summary()
        self.assertIn("status=parse_failed", summary)
        self.assertIn("finish=length", summary)
        self.assertIn("reasoning_len=900", summary)

    def test_decision_summary_records_empty_plan_and_ok(self):
        d = _make_director([
            json.dumps({"plan": "暂且观望", "commands": []}),
            json.dumps({"plan": "进攻河北", "commands": [{"from": "北京", "to": "河北", "ratio": 0.5}]}),
        ])
        d.generate_commands(_make_state(), 1)
        self.assertIn("status=empty_plan", d.last_decision_summary())
        self.assertIn("暂且观望", d.last_decision_summary())

        d.generate_commands(_make_state(), 1)
        self.assertIn("status=ok cmds=1/1", d.last_decision_summary())

    def test_prompt_includes_chat_last_plan_and_hides_enemy_troops(self):
        resp1 = json.dumps({"plan": "与玩家2保持观察", "commands": []})
        resp2 = json.dumps({"plan": "进攻山东", "commands": []})
        d = _make_director([resp1, resp2])
        room = ChatRoom()
        room.add_message(ChatMessage(2, "玩家2", "先打中立吧", 3))

        state = _make_state()
        d.generate_commands(state, 1, chat_room=room, battle_lines=["上回合无战斗"])
        prompt1 = d._call.call_args_list[0][0][0]
        self.assertIn("先打中立吧", prompt1)
        self.assertIn("上回合无战斗", prompt1)
        self.assertNotIn("88", prompt1)
        self.assertNotIn("44", prompt1)

        d.generate_commands(state, 1, chat_room=room)
        prompt2 = d._call.call_args_list[1][0][0]
        self.assertIn("与玩家2保持观察", prompt2)

        d.reset()
        self.assertEqual(d._last_plan, "")


class TestLLMOpponentAndSetup(unittest.TestCase):
    def test_llm_opponent_set_context_act_and_reset(self):
        resp = json.dumps({"commands": [{"from": "北京", "to": "河北", "ratio": 0.5}]})
        director = _make_director(resp)
        from ai.envs.opponents import LLMOpponent

        opp = LLMOpponent(1, director)
        room = ChatRoom()
        room.add_message(ChatMessage(2, "玩家2", "先停火", 3))
        opp.set_context(room, ["北京→天津 攻占"])

        cmds = opp.act(_make_state())
        self.assertEqual(len(cmds), 1)
        prompt = director._call.call_args[0][0]
        self.assertIn("先停火", prompt)
        self.assertIn("北京→天津 攻占", prompt)

        opp.reset()
        self.assertIsNone(opp._chat_room)
        self.assertIsNone(opp._battle_lines)
        self.assertEqual(director._last_plan, "")

    def test_setup_ai_creates_llm_opponent_and_diplomat_with_custom_models(self):
        from game.ui.ai_game_ui import run_ai_diplomacy, setup_ai

        m = _make_state().game_map
        ai_cfg = {
            1: {"type": "llm", "model": "model-a", "persona": "aggressive", "diplomat": True},
            2: {"type": "llm", "model": "model-b", "persona": "default", "diplomat": True},
        }
        with patch("llm.base.OpenAI"):
            opponents, diplomats = setup_ai(ai_cfg, m)

        self.assertEqual(set(opponents.keys()), {1, 2})
        self.assertEqual(opponents[1].director._model, "model-a")
        self.assertEqual(opponents[2].director._model, "model-b")
        self.assertEqual(diplomats[1]._model, "model-a")
        self.assertEqual(diplomats[2]._model, "model-b")

        state = _make_state()
        room = ChatRoom()
        diplomats[1]._call = MagicMock(return_value="玩家2，我们结盟！")
        diplomats[2]._call = MagicMock(return_value="好，共同对付中立。")
        opponents[1].director._call = MagicMock(return_value=json.dumps({"commands": [{"from": "天津", "to": "山东", "ratio": 0.5}]}))
        opponents[2].director._call = MagicMock(return_value=json.dumps({"commands": []}))

        run_ai_diplomacy(diplomats, {1, 2}, state, room, opponents=opponents)
        self.assertEqual(room._messages[0].sender_name, "霸王")
        cmds1 = opponents[1].act(state)
        self.assertEqual(len(cmds1), 1)
        p1_prompt = opponents[1].director._call.call_args[0][0]
        self.assertIn("玩家2，我们结盟！", p1_prompt)
        self.assertIn("好，共同对付中立。", p1_prompt)
        self.assertIn("玩家1(霸王)", p1_prompt)
        self.assertIn("玩家2(谋士)", p1_prompt)

    def test_collect_ai_commands_writes_llm_summary_even_when_empty(self):
        import tempfile
        from pathlib import Path
        from game.ui.ai_game_ui import collect_ai_commands
        from ai.envs.opponents import LLMOpponent

        d = _make_director(json.dumps({"plan": "蓄力待发", "commands": []}))
        opp = LLMOpponent(1, d)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "ai_decision.log"
            cmds = collect_ai_commands({1: opp}, log_path, _make_state(), 1)
            self.assertEqual(cmds, [])
            content = log_path.read_text(encoding="utf-8")
            self.assertIn("[LLM] status=empty_plan", content)
            self.assertIn("蓄力待发", content)
