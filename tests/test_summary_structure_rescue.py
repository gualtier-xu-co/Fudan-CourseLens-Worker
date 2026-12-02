"""V010-IMPORT-GATE-1 空结构防复发钉：内化重掷+章面确定性恢复。

REGEN-R22 定谳（2026-10-31）：导入门拒 signature ×2/11（669766 t1/685785 t2）
根因=合并响应「md 完整但结构面（key_takeaways/doc.summary_notes/chapters）
全空」的纯生成方差——同讲对掷 t2 过门实证，非解析容错/装配竞态。旧链降级
出货后被客户端导入读面门（_summary_reading_faces_empty 四面联合归零）
fail-closed 拒收=整链窗口成本全废。本文件逐钉：
①梯后空结构检出（要点面+章面双空=保拒收形态）→内化重掷恰一次（变异双向：
  痊愈采用/仍败维持降级出货，绝不无限重掷）；
②章面确定性恢复（doc.sections 已过锚门时零 LLM 重建 chapters 面，负向变异：
  doc 缺席/锚不合法=不编造）；
③REGEN 同形态端到端复现钉（window_skipped+空结构面→恢复可导入产物）。
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from courselens_worker import llm
from courselens_worker.llm import (
    _SUMMARY_MERGE_PROMPT_TEACHING,
    _SUMMARY_STRUCTURE_RETRY_NUDGE,
    REVIEW_VIEWS_ENV,
    SUMMARY_THINKING_ENV,
    create_summary,
)


def _transcript(count: int) -> list[dict]:
    return [
        {"start_ms": index * 1000, "end_ms": (index + 1) * 1000, "text": f"text-{index}"}
        for index in range(count)
    ]


def _transcript_minutes(minutes: int) -> list[dict]:
    """分钟级合成转写（60s/段）：chapters_v2 板块校验（≥3 块、块间 ≥180s）
    与体量门激活下限（30 分钟）都需要真实时长的讲次形状。"""
    return [
        {
            "start_ms": index * 60_000,
            "end_ms": (index + 1) * 60_000,
            "text": f"text-{index}",
        }
        for index in range(minutes)
    ]


def _part(markdown: str) -> dict:
    return {"markdown": markdown, "chapters": []}


def _doc_section(title: str, start_ms: int, point: str) -> dict:
    return {
        "title": title,
        "start_ms": start_ms,
        "points": [{"text": point, "anchor_ms": start_ms}],
    }


def _structure_light(markdown: str) -> str:
    """REGEN-R22 拒收掷同形态：md 完整、chapters 空表、无要点面/doc 面。"""
    return json.dumps({"markdown": markdown, "chapters": []})


def _rescued_merge(markdown: str) -> str:
    return json.dumps({
        "markdown": markdown,
        "chapters": [
            {"title": "第一节", "start_ms": 60_000, "summary": "开场与课程安排"},
            {"title": "第二节", "start_ms": 120_000, "summary": "核心推导"},
        ],
        "key_takeaways": ["要点一", "要点二", "要点三"],
        "doc": {
            "overview": "概览",
            "sections": [
                _doc_section("第一节", 60_000, "开场与课程安排"),
                _doc_section("第二节", 120_000, "核心推导"),
            ],
        },
    })


class StructureRescueTests(unittest.TestCase):
    """钉①：梯后空结构检出 → 内化重掷恰一次；痊愈采用/仍败降级（变异双向）。"""

    def _run(self, merge_responses):
        calls: list[dict] = []
        lines: list[str] = []
        queue = list(merge_responses)

        def fake_chat(api_key, messages, **kwargs):
            if messages[0]["content"] == _SUMMARY_MERGE_PROMPT_TEACHING:
                user = messages[1]["content"]
                calls.append({"nudge": user.endswith(_SUMMARY_STRUCTURE_RETRY_NUDGE)})
                return queue.pop(0) if queue else _structure_light("final-md")
            return json.dumps(_part("part"))

        env = {SUMMARY_THINKING_ENV: "", REVIEW_VIEWS_ENV: "off"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch("courselens_worker.llm._chat", side_effect=fake_chat),
            patch("courselens_worker.llm._emit_telemetry", side_effect=lines.append),
        ):
            # 3 分钟合成讲次：痊愈候选的章/doc 锚（60s/120s）落在锚白名单内
            #（零锚滤丢项干扰），且体量门未激活（<30 分钟）——隔离重掷钉本身。
            result = create_summary(
                "k", title="t", transcript=_transcript_minutes(3), ppt_pages=[]
            )
        return result, calls, lines

    def test_rescue_heals_and_adopts(self):
        # 合并梯两掷皆空结构（REGEN 669766 t1 同形态）→ 第三掷（内化重掷）痊愈。
        result, calls, lines = self._run([
            _structure_light("md-a"),
            _structure_light("md-b"),
            _rescued_merge("md-rescued"),
        ])
        # 恰一次内化重掷：梯内 2 掷+重掷 1 掷，绝不无限重掷。
        self.assertEqual(len(calls), 3, calls)
        self.assertTrue(calls[-1]["nudge"], calls)
        self.assertFalse(any(call["nudge"] for call in calls[:-1]), calls)
        self.assertEqual(result["markdown"], "md-rescued")
        self.assertEqual(len(result["key_takeaways"]), 3)
        self.assertEqual(len(result["chapters"]), 2)
        self.assertEqual(result["deep_usage"]["merge_structure_retries"], 1)
        self.assertEqual(result["deep_usage"]["takeaways_missing"], 0)
        self.assertTrue(any(line == "stage=summary-merge-structure-rescue" for line in lines))
        self.assertTrue(any(line == "stage=summary-merge-structure-rescued" for line in lines))

    def test_rescue_exhausted_keeps_degraded_ship_visible(self):
        # 重掷仍空结构=维持降级出货（导入门照旧守卫）；计数留痕=失败可见。
        result, calls, lines = self._run([
            _structure_light("md-a"),
            _structure_light("md-b"),
            _structure_light("md-rescue-still-empty"),
        ])
        self.assertEqual(len(calls), 3, calls)
        self.assertEqual(result["deep_usage"]["merge_structure_retries"], 1)
        self.assertEqual(result["deep_usage"]["takeaways_missing"], 1)
        self.assertEqual(result["key_takeaways"], [])
        self.assertTrue(any(line == "stage=summary-merge-structure-rescue" for line in lines))
        self.assertFalse(any(line == "stage=summary-merge-structure-rescued" for line in lines))

    def test_no_rescue_when_takeaways_face_present(self):
        # 要点面在场=非保拒收形态（RXFIX-2 既有降级纪律管辖），零额外重掷。
        result, calls, _lines = self._run([
            json.dumps({"markdown": "md", "chapters": [], "key_takeaways": ["要点"]}),
        ])
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(result["deep_usage"]["merge_structure_retries"], 0)


class ChaptersFaceRecoveryTests(unittest.TestCase):
    """钉②：章面确定性恢复（保拒收形态下从 chapters_v2 板块切片零 LLM 重建）
    +负向变异（要点面在场/短讲次=不恢复，诚实空态保持）。"""

    def _run_merge(self, merge_response, minutes=17):
        lines: list[str] = []

        def fake_chat(api_key, messages, **kwargs):
            if messages[0]["content"] == _SUMMARY_MERGE_PROMPT_TEACHING:
                return merge_response
            return json.dumps(_part("part"))

        env = {SUMMARY_THINKING_ENV: "", REVIEW_VIEWS_ENV: "off"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch("courselens_worker.llm._chat", side_effect=fake_chat),
            patch("courselens_worker.llm._emit_telemetry", side_effect=lines.append),
        ):
            # 17 分钟合成讲次：chapters_v2 板块校验可达（≥3 块）且体量门未激活
            #（<30 分钟）——隔离章面恢复钉本身。
            result = create_summary(
                "k", title="t", transcript=_transcript_minutes(minutes), ppt_pages=[]
            )
        return result, lines

    def test_structure_light_form_recovers_chapters_from_blocks(self):
        # REGEN-R22 拒收掷同形态：要点面/章面/notes/terms 全空 → 内化重掷（同
        # 形仍空）→ 保拒收形态检出 → chapters_v2 板块切片恢复章面（真实转写
        # 时间轴分块，非编造结构）→ 读面门放行形态。
        merge_response = json.dumps({
            "markdown": "md",
            "chapters": [],
            "doc": {
                "overview": "概览",
                "sections": [_doc_section("第一节", 60_000, "开场与课程安排")],
            },
        })
        result, lines = self._run_merge(merge_response)
        self.assertEqual(result["deep_usage"]["merge_structure_retries"], 1)
        recovered = result["deep_usage"]["chapters_face_recovered"]
        self.assertGreaterEqual(recovered, 3)
        self.assertEqual(len(result["chapters"]), recovered)
        for item in result["chapters"]:
            self.assertTrue(item["title"])
            self.assertTrue(item["summary"])
        self.assertTrue(any(
            line.startswith("stage=summary-chapters-face-recovered") for line in lines
        ))
        self.assertTrue((result.get("doc") or {}).get("sections"))

    def test_structure_light_without_doc_also_recovers(self):
        # REGEN 拒收掷重放实证：模型 doc 候选锚全离格=llm_doc None、doc 面系本
        # 地板块兜底——恢复源=chapters_v2 板块（与 doc 兜底同源），doc 缺席同恢复。
        merge_response = json.dumps({"markdown": "md", "chapters": []})
        result, _lines = self._run_merge(merge_response)
        self.assertGreaterEqual(result["deep_usage"]["chapters_face_recovered"], 3)
        self.assertTrue(result["chapters"])

    def test_no_recovery_when_takeaways_face_present(self):
        # 负向变异：要点面在场=导入门本就放行（RXFIX-2 降级纪律管辖），不扩面
        # 改变健康路径语义——chapters 恒空=诚实空态。
        merge_response = json.dumps({
            "markdown": "md",
            "chapters": [],
            "key_takeaways": ["要点"],
        })
        result, _lines = self._run_merge(merge_response)
        self.assertEqual(result["chapters"], [])
        self.assertEqual(result["deep_usage"]["chapters_face_recovered"], 0)
        self.assertEqual(result["deep_usage"]["merge_structure_retries"], 0)

    def test_no_recovery_on_short_lecture(self):
        # 负向变异：3 分钟讲次板块校验不可达（<3 块）=chapters_v2 None → 恢复
        # 源缺席，绝不降级编造板块。
        merge_response = json.dumps({"markdown": "md", "chapters": []})
        result, _lines = self._run_merge(merge_response, minutes=3)
        self.assertEqual(result["chapters"], [])
        self.assertEqual(result["deep_usage"]["chapters_face_recovered"], 0)


class RegenSignatureReplayTests(unittest.TestCase):
    """钉③：REGEN-R22 拒收掷同形态端到端复现（window_skipped+空结构面+重掷
    仍败最坏情形）——章面板块恢复兜底=读面门放行形态。"""

    def test_skipped_window_and_structure_light_chain_recovers(self):
        # 669766 t1 复现剧本（最坏情形）：窗口 A 穷尽重试全败（skip 计数）+
        # 合并空结构两掷+内化重掷同形仍空 → 旧链=四面归零必被导入读面门拒收；
        # 新链=章面板块恢复兜底（chapters 面非空=读面门放行形态）。
        bad = json.dumps({"markdown": "", "chapters": []})
        calls: list[str] = []

        def fake_chat(api_key, messages, **kwargs):
            if messages[0]["content"] == _SUMMARY_MERGE_PROMPT_TEACHING:
                calls.append("merge")
                return _structure_light("md-a" if calls.count("merge") == 1 else "md-b")
            user = messages[1]["content"]
            calls.append("a" if "text-0\"" in user[:400] else "b")
            if calls[-1] == "a":
                return bad
            return json.dumps(_part("part-b"))

        env = {SUMMARY_THINKING_ENV: "", REVIEW_VIEWS_ENV: "off"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch("courselens_worker.llm._chat", side_effect=fake_chat),
        ):
            # 130 分钟合成讲次：两窗（>120 段）+板块校验可达（≥3 块）。
            result = create_summary(
                "k", title="t", transcript=_transcript_minutes(130), ppt_pages=[]
            )
        self.assertEqual(result["deep_usage"]["window_skipped"], 1)
        self.assertEqual(result["deep_usage"]["merge_structure_retries"], 1)
        # 恢复产物章面+doc 面非空=导入读面门放行形态（对照 REGEN 拒收签名：
        # 四面归零）。要点面仍空=降级警告照旧（诚实可见）。
        self.assertEqual(result["key_takeaways"], [])
        self.assertTrue(result["chapters"])
        self.assertTrue((result.get("doc") or {}).get("sections"))
        self.assertGreaterEqual(result["deep_usage"]["chapters_face_recovered"], 3)


if __name__ == "__main__":
    unittest.main()
