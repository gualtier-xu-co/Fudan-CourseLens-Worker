"""V010-CHSUM-ROOT-1 钉测：章卡 summary 退化族生成侧根修（NUM-COMPLETE-1 §③ 路由）。

五层钉面（全部离线零活体）：
①normalize_chapter_summary——『；；；』纯分隔符串归空（空串跨窗拼接残留族）；
  『a；b；c』多段实质连接=健康形态零触碰（半器讲次标定）；
②enforce_chapter_count 拼接面——空/纯分隔符不入拼接（旧式 first+"；"+second
  对空串生成『；』且端部无 strip=分隔符串制造点）；
③fill_empty_chapter_summaries——空 summary 从该章转写切片抽确定性首句（真实
  内容非编造；碎片头跳过取次句；无切片=诚实留空）；计数返回；
④prompt 面——窗口基础串 summary 实质要求在场（startswith 钉不动）+合并教学
  规则章卡 summary 句在场（变体结构钉不动、基础串 299/300 防膨胀钉不动）；
⑤链级集成——合并层产出空 summary 章卡时 create_summary 兜底填实+deep_usage
  闭集计数挂账。
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from courselens_worker.llm import (
    _STEM_TEACHING_RULES,
    _SUMMARY_MERGE_PROMPT,
    _SUMMARY_MERGE_PROMPT_TEACHING,
    _SUMMARY_WINDOW_PROMPT,
    create_summary,
)
from courselens_worker.summary_contract import (
    enforce_chapter_count,
    fill_empty_chapter_summaries,
    normalize_chapter_summary,
)

import courselens_worker.llm as llm  # noqa: E402  (替身 patch 目标模块引用)


def _transcript(minutes: float) -> list[dict]:
    count = max(1, int(minutes))
    return [
        {
            "start_ms": index * 60_000,
            "end_ms": (index + 1) * 60_000,
            "text": f"第{index}分钟的内容。",
        }
        for index in range(count)
    ]


def _part(markdown: str) -> dict:
    return {"markdown": markdown, "chapters": []}


def _thick_markdown(chars: int) -> str:
    line = "本讲机制推导要点覆盖全部章节时间轴，内容充实无留白。"
    return "".join(line[index % len(line)] for index in range(chars))


class NormalizeChapterSummaryTests(unittest.TestCase):
    """纯分隔符串归空族钉面（残留族同修；健康形态零触碰）。"""

    def test_pure_separator_runs_collapse_to_empty(self):
        for value in ("；", "；；", "；；；；；", "。", "。；", "；。；", " ", "", None):
            self.assertEqual(normalize_chapter_summary(value), "", repr(value))

    def test_healthy_joined_summary_untouched(self):
        value = "本章研究频率特性；其二开关特性为数字电路两状态。"
        self.assertEqual(normalize_chapter_summary(value), value)

    def test_internal_separator_runs_shaped(self):
        self.assertEqual(
            normalize_chapter_summary("机制讲解；；推导展开。"),
            "机制讲解；推导展开。",
        )

    def test_real_summary_kept(self):
        value = "反相器 β 取值决定延时与功耗权衡。"
        self.assertEqual(normalize_chapter_summary(value), value)


class EnforceChapterCountJoinTests(unittest.TestCase):
    """数量帽合并拼接面：空串过滤（旧式空串相连=分隔符串制造点根修）。"""

    @staticmethod
    def _chapters(summaries: list[str]) -> list[dict]:
        return [
            {"title": f"章节{index}", "start_ms": index * 120_000, "summary": summary}
            for index, summary in enumerate(summaries)
        ]

    def test_all_empty_summaries_merge_to_empty_not_separators(self):
        # 12 分钟 → 帽=4；6 章 → 2 次合并；全空 summary 不产『；』串。
        merged = enforce_chapter_count(self._chapters([""] * 6), 12 * 60_000)
        self.assertLessEqual(len(merged), 4)
        for item in merged:
            self.assertEqual(item["summary"], "", repr(item))

    def test_separator_only_inputs_treated_as_empty(self):
        merged = enforce_chapter_count(
            self._chapters(["；", "；；", "", "；", "", "；；"]), 12 * 60_000
        )
        for item in merged:
            self.assertEqual(item["summary"], "", repr(item))

    def test_real_summary_survives_merge_without_separator_prefix(self):
        merged = enforce_chapter_count(
            self._chapters(["", "β 取值决定延时与功耗的权衡。", "", "", "", ""]), 12 * 60_000
        )
        joined = "；".join(item["summary"] for item in merged)
        self.assertIn("β 取值决定延时与功耗的权衡。", joined)
        for item in merged:
            summary = item["summary"]
            if summary:
                self.assertFalse(summary.startswith("；"), repr(summary))
                self.assertFalse(summary.endswith("；"), repr(summary))

    def test_real_plus_real_joined_content_preserved(self):
        # 真实多段拼接保留双内容；拼接面的『。；』run 收口整形单句号（TB-P1-1
        # 闭集语义、内容零损），无分隔符串残留。
        merged = enforce_chapter_count(
            self._chapters(["甲章要点。", "乙章要点。", "", "", "", ""]), 12 * 60_000
        )
        joined = [item["summary"] for item in merged if item["summary"]]
        self.assertTrue(any("甲章要点。乙章要点。" == value for value in joined), joined)


class FillEmptyChapterSummariesTests(unittest.TestCase):
    """兜底层：空 summary 章卡从转写切片抽确定性首句（真实内容非编造）。"""

    TRANSCRIPT = [
        {"start_ms": 0, "end_ms": 1_000, "text": "嗯。"},
        {"start_ms": 1_000, "end_ms": 2_000, "text": "本讲讲解二极管特性与工作区划分。"},
        {"start_ms": 60_000, "end_ms": 61_000, "text": "后面看三极管三个工作区与电流关系。"},
    ]

    def test_empty_and_separator_only_chapters_filled_from_transcript(self):
        chapters = [
            {"title": "章A", "start_ms": 0, "summary": "；；"},
            {"title": "章B", "start_ms": 60_000, "summary": ""},
        ]
        count = fill_empty_chapter_summaries(chapters, self.TRANSCRIPT)
        self.assertEqual(count, 2)
        self.assertEqual(chapters[0]["summary"], "本讲讲解二极管特性与工作区划分")
        self.assertEqual(chapters[1]["summary"], "后面看三极管三个工作区与电流关系")

    def test_healthy_summaries_untouched(self):
        chapters = [{"title": "章A", "start_ms": 0, "summary": "已有实质摘要内容完整。"}]
        count = fill_empty_chapter_summaries(chapters, self.TRANSCRIPT)
        self.assertEqual(count, 0)
        self.assertEqual(chapters[0]["summary"], "已有实质摘要内容完整。")

    def test_last_chapter_slices_to_transcript_end(self):
        chapters = [{"title": "章尾", "start_ms": 60_000, "summary": ""}]
        count = fill_empty_chapter_summaries(chapters, self.TRANSCRIPT)
        self.assertEqual(count, 1)
        self.assertEqual(chapters[0]["summary"], "后面看三极管三个工作区与电流关系")

    def test_no_transcript_slices_stays_honestly_empty(self):
        chapters = [{"title": "章A", "start_ms": 0, "summary": ""}]
        count = fill_empty_chapter_summaries(chapters, [])
        self.assertEqual(count, 0)
        self.assertEqual(chapters[0]["summary"], "")

    def test_discourse_fragment_head_skipped_to_next_sentence(self):
        transcript = [
            {"start_ms": 0, "end_ms": 2_000, "text": (
                "所以本节讲放大电路的静态工作点与负载线作图。"
                "晶体管放大电路的静态工作点由基极电流与集电极电阻共同决定。"
            )},
        ]
        chapters = [{"title": "章A", "start_ms": 0, "summary": ""}]
        count = fill_empty_chapter_summaries(chapters, transcript)
        self.assertEqual(count, 1)
        self.assertEqual(
            chapters[0]["summary"],
            "晶体管放大电路的静态工作点由基极电流与集电极电阻共同决定",
        )

    def test_fallback_is_never_empty_string_content_only_honest_empty(self):
        # 切片内无任何段=诚实留空（计数 0），绝不编造占位文本。
        chapters = [{"title": "章A", "start_ms": 120_000, "summary": ""}]
        count = fill_empty_chapter_summaries(chapters, self.TRANSCRIPT)
        self.assertEqual(count, 0)
        self.assertEqual(chapters[0]["summary"], "")


class PromptSubstanceRequirementTests(unittest.TestCase):
    """④prompt 面：窗口/合并 summary 实质要求在场；既有结构钉不动。"""

    def test_window_prompt_carries_summary_requirement(self):
        self.assertIn("实质摘要", _SUMMARY_WINDOW_PROMPT)
        self.assertIn("不得为空", _SUMMARY_WINDOW_PROMPT)
        self.assertTrue(_SUMMARY_WINDOW_PROMPT.startswith("你是严谨的课程学习助理"))

    def test_merge_teaching_rules_carry_chapter_summary_requirement(self):
        self.assertIn("summary 必须写该章一句话实质摘要", _STEM_TEACHING_RULES)
        self.assertTrue(_SUMMARY_MERGE_PROMPT_TEACHING.startswith(_SUMMARY_MERGE_PROMPT))
        self.assertTrue(_SUMMARY_MERGE_PROMPT_TEACHING.endswith(_STEM_TEACHING_RULES))

    def test_merge_base_prompt_no_inflation(self):
        # 299/300 防膨胀钉同源复钉（本道加字只走窗口基础串与教学规则变体）。
        self.assertLessEqual(len(_SUMMARY_MERGE_PROMPT), 300)


class CreateSummaryFallbackIntegrationTests(unittest.TestCase):
    """⑤链级集成：合并层空 summary 章卡被兜底填实+deep_usage 闭集计数挂账。"""

    def test_empty_chapter_summaries_filled_with_transcript_sentences(self):
        merge_response = json.dumps({
            "markdown": _thick_markdown(4_500),
            "chapters": [
                {"title": "开篇与组织", "start_ms": 0, "summary": ""},
                {"title": "后半段展开", "start_ms": 40 * 60_000, "summary": "；；"},
            ],
            "key_takeaways": ["要点一"],
        })

        def fake_chat(api_key, messages, **kwargs):
            if messages[0]["content"] != _SUMMARY_MERGE_PROMPT_TEACHING:
                return json.dumps(_part("窗口笔记"))
            return merge_response

        with patch.dict(os.environ, {llm.SUMMARY_THINKING_ENV: "", llm.REVIEW_VIEWS_ENV: "off"}, clear=False):
            with patch("courselens_worker.llm._chat", side_effect=fake_chat):
                result = create_summary(
                    "k", title="t", transcript=_transcript(80), ppt_pages=[],
                )
        chapters = result["chapters"]
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[0]["summary"], "第0分钟的内容")
        self.assertEqual(chapters[1]["summary"], "第40分钟的内容")
        self.assertEqual(result["deep_usage"]["chapter_summary_fallback"], 2)

    def test_healthy_chapter_summaries_pass_through_without_fallback(self):
        merge_response = json.dumps({
            "markdown": _thick_markdown(4_500),
            "chapters": [
                {"title": "开篇与组织", "start_ms": 0, "summary": "本讲绪论与学习方法。"},
                {"title": "后半段展开", "start_ms": 40 * 60_000, "summary": "PN 结频率特性推导。"},
            ],
            "key_takeaways": ["要点一"],
        })

        def fake_chat(api_key, messages, **kwargs):
            if messages[0]["content"] != _SUMMARY_MERGE_PROMPT_TEACHING:
                return json.dumps(_part("窗口笔记"))
            return merge_response

        with patch.dict(os.environ, {llm.SUMMARY_THINKING_ENV: "", llm.REVIEW_VIEWS_ENV: "off"}, clear=False):
            with patch("courselens_worker.llm._chat", side_effect=fake_chat):
                result = create_summary(
                    "k", title="t", transcript=_transcript(80), ppt_pages=[],
                )
        summaries = [item["summary"] for item in result["chapters"]]
        self.assertEqual(summaries, ["本讲绪论与学习方法。", "PN 结频率特性推导。"])
        self.assertEqual(result["deep_usage"]["chapter_summary_fallback"], 0)


if __name__ == "__main__":
    unittest.main()
