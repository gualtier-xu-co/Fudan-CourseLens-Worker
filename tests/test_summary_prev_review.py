"""V010-REVIEW-SECTION-1 防复发钉（worker 侧）。

REGEN-ADJ-1 定谳的跨讲复习面缺失（旧版末节「上一章公式要点表」段在
transcript-only 链不再产出）+ 旧版该段携带课件页眉联系人面（PII 必须恒
零）。本文件四组钉：
1. PII 闸闭集双向（有 PII→洗；无 PII→原样；幂等）；
2. _sanitize_prev_review 消费面守卫（畸形收紧/截帽/PII 复滤）；
3. _ensure_prev_review_section 复习段在场兜底（md/doc 双面；模型已写零重复）；
4. 全链行为：无 prev_review=逐位旧行为（merge system 精确等值+无键+计数
   恒 0）；有 prev_review=数据通道+后缀指令+worker 侧 PII 复滤+兜底在场。
全部零网络（patch _chat），合成转写不含任何真实课程信息。
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from courselens_worker import llm as llm_mod
from courselens_worker.llm import (
    _MERGE_REVIEW_RULES,
    _PREV_REVIEW_TITLE,
    _SUMMARY_MERGE_PROMPT_TEACHING,
    _SUMMARY_WINDOW_PROMPT,
    _ensure_prev_review_section,
    _sanitize_prev_review,
    create_summary,
)
from courselens_worker.runner import process_job
from shared.contact_pii_guard import filter_contact_pii, has_contact_pii


class ContactPiiGuardTests(unittest.TestCase):
    """PII 过滤闸闭集双向钉（REGEN-ADJ-1 发现②防复发）。"""

    def test_pii_forms_are_redacted(self) -> None:
        samples = [
            "邮箱：zhangsan@fudan.edu.cn",
            "电话：13812345678",
            "座机 021-65641234 请勿外传",
            "主讲人：张三；邮箱：z@fudan.edu.cn",
            "Email: teacher@example.edu.cn",
        ]
        for sample in samples:
            self.assertTrue(has_contact_pii(sample), sample)
            filtered = filter_contact_pii(sample)
            self.assertFalse(has_contact_pii(filtered), filtered)
            # 页眉整行形态=丢行（空）；键值对/裸值形态=占位。
            self.assertTrue(
                filtered.strip() == "" or "[联系方式已隐去]" in filtered, filtered,
            )

    def test_clean_content_passes_verbatim(self) -> None:
        clean = "pn结频率特性：特征频率 fT 由基区渡越时间决定；公式推导见上节。"
        self.assertFalse(has_contact_pii(clean))
        self.assertEqual(filter_contact_pii(clean), clean)

    def test_filter_is_idempotent(self) -> None:
        dirty = "联系人：李四，邮箱：lisi@fudan.edu.cn，电话13912345678"
        once = filter_contact_pii(dirty)
        twice = filter_contact_pii(once)
        self.assertEqual(once, twice)


class SanitizePrevReviewTests(unittest.TestCase):
    def test_malformed_shapes_collapse_to_none(self) -> None:
        self.assertIsNone(_sanitize_prev_review(None))
        self.assertIsNone(_sanitize_prev_review("points"))
        self.assertIsNone(_sanitize_prev_review({"terms": ["甲"]}))
        self.assertIsNone(_sanitize_prev_review({"points": []}))
        self.assertIsNone(_sanitize_prev_review({"points": ["", "  "]}))

    def test_points_and_terms_are_bounded_and_pii_filtered(self) -> None:
        pack = _sanitize_prev_review({
            "prev_title": "  第二讲 pn结频率特性 ",
            "prev_sub": "2001",
            "points": [f"要点{index}" for index in range(20)] + ["邮箱：a@fudan.edu.cn"],
            "terms": [f"术语{index}" for index in range(20)],
        })
        self.assertIsNotNone(pack)
        self.assertEqual(len(pack["points"]), 12)          # 条数帽
        self.assertEqual(len(pack["terms"]), 16)
        self.assertEqual(pack["prev_title"], "第二讲 pn结频率特性")
        self.assertEqual(pack["prev_sub"], "2001")
        # 单点字符帽：140 字截断（总量界=12×140+16×40 由 per-item 帽保证）。
        fat = _sanitize_prev_review({"points": ["很" * 300]})
        self.assertEqual(len(fat["points"][0]), 140)

    def test_pii_inside_payload_is_refiltered(self) -> None:
        pack = _sanitize_prev_review({
            "points": [
                "内建电场由扩散与漂移平衡（主讲人：张三）",
                "课件见邮箱 zhangsan@fudan.edu.cn 请查收",
                "联系电话 13812345678 已归档",
            ],
        })
        self.assertIsNotNone(pack)
        for point in pack["points"]:
            self.assertFalse(has_contact_pii(point), point)
        joined = " ".join(pack["points"])
        self.assertIn("[联系方式已隐去]", joined)

    def test_fragment_titled_points_are_dropped(self) -> None:
        """碎片题兜底（一掷 669766 实证伤型：junk 章逐字进复习段 doc 面）。

        边界如实：泛名题（「本讲内容」族）是 JUNK-SECTION-1 定谳的谓词外
        独立通道（防误删健康疑问式/「我」字头概念题），本兜底不收——该面
        由素材构建器 chapters 优先（板级守卫净面）上游阻断。
        """
        pack = _sanitize_prev_review({
            "points": [
                "喂：喂。 不是。 懂。",
                "点接触式晶体管的结构与放大机制：两侧金膜与锗形成独立点接触。",
                "开关过程与存储时间：反向抽取电流由串联电压形成。",
            ],
        })
        self.assertIsNotNone(pack)
        joined = " ".join(pack["points"])
        self.assertNotIn("喂", joined)
        self.assertIn("点接触式晶体管", joined)
        self.assertIn("开关过程与存储时间", joined)


class EnsurePrevReviewSectionTests(unittest.TestCase):
    def _doc(self) -> dict:
        return {"sections": [
            {"start_ms": 0, "title": "开场", "source": "semantic",
             "points": [{"text": "点甲", "anchor_ms": 0}], "formulas": []},
            {"start_ms": 60_000, "title": "主体", "source": "semantic",
             "points": [{"text": "点乙", "anchor_ms": 60_000}], "formulas": []},
        ]}

    def test_fallback_appends_both_faces_after_last_anchor(self) -> None:
        value = {"markdown": "## 主体\n\n- 点乙"}
        doc = self._doc()
        stats = _ensure_prev_review_section(
            value, doc, {"points": ["复习点一", "复习点二"], "terms": ["特征频率"]},
        )
        self.assertEqual(stats, {"md": 1, "doc": 1})
        self.assertIn(f"## {_PREV_REVIEW_TITLE}", value["markdown"])
        self.assertIn("- 复习点一", value["markdown"])
        appended = doc["sections"][-1]
        self.assertEqual(appended["title"], _PREV_REVIEW_TITLE)
        self.assertEqual(appended["source"], "semantic")
        self.assertEqual(appended["start_ms"], 60_000)      # 沿末节锚
        self.assertEqual(
            [item["anchor_ms"] for item in appended["points"]], [60_000, 60_000],
        )
        self.assertEqual(appended["formulas"], [])

    def test_absent_pack_is_noop(self) -> None:
        value = {"markdown": "## 主体"}
        doc = self._doc()
        before_md = value["markdown"]
        before_len = len(doc["sections"])
        stats = _ensure_prev_review_section(value, doc, None)
        self.assertEqual(stats, {"md": 0, "doc": 0})
        self.assertEqual(value["markdown"], before_md)
        self.assertEqual(len(doc["sections"]), before_len)

    def test_model_written_section_is_not_duplicated(self) -> None:
        value = {"markdown": f"## {_PREV_REVIEW_TITLE}\n\n- 模型自己写的复习点"}
        doc = self._doc()
        doc["sections"].append({
            "start_ms": 60_000, "title": _PREV_REVIEW_TITLE, "source": "semantic",
            "points": [{"text": "模型自己写的复习点", "anchor_ms": 60_000}],
            "formulas": [],
        })
        stats = _ensure_prev_review_section(
            value, doc, {"points": ["兜底点"]},
        )
        self.assertEqual(stats, {"md": 0, "doc": 0})
        self.assertEqual(len(doc["sections"]), 3)
        self.assertNotIn("兜底点", value["markdown"])


def _summary_job(extra_payload: dict | None = None) -> dict:
    payload: dict = {
        "title": "合成课程",
        "transcript": [
            {"start_ms": index * 1000, "end_ms": (index + 1) * 1000, "text": f"text-{index}"}
            for index in range(130)
        ],
        "slides": [],
        "checkpoint": {},
    }
    if extra_payload:
        payload.update(extra_payload)
    return {
        "job_kind": "summary",
        "task_id": "task-review-section",
        "input_hash": "0" * 64,
        "pipeline": {"version": "test-v2"},
        "payload": payload,
        "secrets": {"deepseek_api_key": "sk-synthetic"},
    }


_FILLER = (
    "本段展开频率特性推导：特征频率由基区渡越时间决定，密勒效应限制上限，"
    "开关特性讨论饱和存储时间。"
)


def _merge_response() -> str:
    # 体量门单过（>3000 字地板）→ merge 恰一次调用（重试梯不触发）。
    markdown = (
        "## 开场\n\n" + (_FILLER + "。") * 36
        + "\n\n## 主体\n\n" + (_FILLER + "。") * 36
    )
    return json.dumps({
        "markdown": markdown,
        "chapters": [
            {"title": "开场", "summary": "引入", "start_ms": 0},
            {"title": "主体", "summary": "展开", "start_ms": 60_000},
        ],
        "key_takeaways": ["要点一", "要点二"],
        "doc": {
            "overview": (_FILLER + "。") * 3,
            "sections": [
                {"title": "开场", "start_ms": 0, "source": "semantic",
                 "points": [{"text": "要点一", "anchor_ms": 0}], "formulas": []},
                {"title": "主体", "start_ms": 60_000, "source": "semantic",
                 "points": [{"text": "要点二", "anchor_ms": 60_000}], "formulas": []},
            ],
            "summary_notes": ["注一", "注二"],
            "terms": [{"name": "特征频率", "symbol": "fT", "note": "渡越时间倒数"}],
        },
    }, ensure_ascii=False)


class FullChainPrevReviewTests(unittest.TestCase):
    """全链行为钉：无包=逐位旧行为；有包=通道+后缀+复滤+兜底在场。"""

    def _run(self, extra_payload: dict | None) -> tuple[dict, list[dict]]:
        captured: list[dict] = []

        def _fake_chat(api_key, messages, **kwargs):
            system = messages[0]["content"]
            captured.append({"system": system, "user": messages[-1]["content"]})
            # 窗口 system=常量+_WINDOW_TEACHING_SUFFIX（STEM-P0-1 恒追加），
            # 合并 system=常量（+本任务后缀）——按前缀路由；窗口响应=JSON 对象。
            if system.startswith(_SUMMARY_WINDOW_PROMPT):
                return json.dumps(
                    {"markdown": "## 窗\n\n" + _FILLER, "chapters": []},
                    ensure_ascii=False,
                )
            return _merge_response()

        with patch.dict(os.environ, {"COURSELENS_REVIEW_VIEWS": "off"}), \
                tempfile.TemporaryDirectory() as tmp, \
                patch("courselens_worker.llm._chat", side_effect=_fake_chat):
            job = _summary_job(extra_payload)
            job["payload"]["transcript"] = job["payload"]["transcript"][:10]
            result = process_job(job)
        return result, captured

    def test_absent_prev_review_is_legacy_byte_identical(self) -> None:
        result, captured = self._run(None)
        summary = result["outputs"]["summary"]
        merge_calls = [
            item for item in captured
            if not item["system"].startswith(_SUMMARY_WINDOW_PROMPT)
        ]
        self.assertEqual(
            len(merge_calls), 1,
            f"unexpected call systems: {[item['system'][:60] for item in captured]}",
        )
        self.assertEqual(merge_calls[0]["system"], _SUMMARY_MERGE_PROMPT_TEACHING)
        self.assertNotIn("prev_review", json.loads(merge_calls[0]["user"]))
        self.assertNotIn(_PREV_REVIEW_TITLE, summary["markdown"])
        self.assertEqual(summary["deep_usage"]["prev_review_fallback_md"], 0)
        self.assertEqual(summary["deep_usage"]["prev_review_fallback_doc"], 0)

    def test_present_prev_review_routes_suffix_and_falls_back(self) -> None:
        result, captured = self._run({
            "prev_review": {
                "prev_sub": "2001",
                "prev_title": "第一讲 pn结基础",
                "points": ["内建电场来自扩散漂移平衡（主讲人：张三）", "特征频率 fT 推导要点"],
                "terms": ["内建电场", "特征频率"],
            },
        })
        summary = result["outputs"]["summary"]
        merge_calls = [
            item for item in captured
            if not item["system"].startswith(_SUMMARY_WINDOW_PROMPT)
        ]
        self.assertEqual(len(merge_calls), 1)
        # 后缀指令：常量面零触碰（旧替身精确路由不受扰），在场 job 才拼接。
        self.assertEqual(
            merge_calls[0]["system"],
            _SUMMARY_MERGE_PROMPT_TEACHING + _MERGE_REVIEW_RULES,
        )
        merge_input = json.loads(merge_calls[0]["user"])
        self.assertIn("prev_review", merge_input)
        # worker 侧 PII 复滤（纵深防御）：客户端即便漏闸也不回流。
        self.assertFalse(
            has_contact_pii(json.dumps(merge_input["prev_review"], ensure_ascii=False))
        )
        self.assertTrue(
            any("[联系方式已隐去]" in item for item in merge_input["prev_review"]["points"])
        )
        # 兜底在场（模型替身未写复习段）：md/doc 双面补节。
        self.assertIn(f"## {_PREV_REVIEW_TITLE}", summary["markdown"])
        sections = summary["doc"]["sections"]
        self.assertEqual(sections[-1]["title"], _PREV_REVIEW_TITLE)
        self.assertEqual(summary["deep_usage"]["prev_review_fallback_md"], 1)
        self.assertEqual(summary["deep_usage"]["prev_review_fallback_doc"], 1)

    def test_create_summary_direct_none_keeps_signature_compatible(self) -> None:
        """加性参数纪律：prev_review=None 的直接调用与历史行为逐位相同。"""

        def _fake_chat(api_key, messages, **kwargs):
            if messages[0]["content"].startswith(_SUMMARY_WINDOW_PROMPT):
                return json.dumps(
                    {"markdown": "## 窗\n\n" + _FILLER, "chapters": []},
                    ensure_ascii=False,
                )
            return _merge_response()

        with patch.dict(os.environ, {"COURSELENS_REVIEW_VIEWS": "off"}), \
                patch("courselens_worker.llm._chat", side_effect=_fake_chat):
            summary = create_summary(
                "sk-synthetic",
                title="合成课程",
                transcript=[
                    {"start_ms": index * 1000, "end_ms": (index + 1) * 1000,
                     "text": f"text-{index}"}
                    for index in range(10)
                ],
                ppt_pages=[],
            )
        self.assertNotIn(_PREV_REVIEW_TITLE, summary["markdown"])
        self.assertEqual(summary["deep_usage"]["prev_review_fallback_md"], 0)


if __name__ == "__main__":
    unittest.main()
