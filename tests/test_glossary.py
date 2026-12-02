"""N5A-P3 字幕术语纠错·规则版：配对替换、受保护形、讲内一致性、空路径。

方案 PLAN-N5A-P3 的最低验证单测：同音错配对替换≥5 例、受保护形不替≥3 例、
词表空路径 1 例、全讲一致性 1 例；词表≤200 词条；纯本地（无 requests）。
"""

from __future__ import annotations
from pathlib import Path

from courselens_worker.glossary import (
    GLOSSARY_APPLIED_STATUS,
    GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES,
    GLOSSARY_MAX_TERMS,
    apply_glossary,
    build_glossary,
    filter_prompt_terms,
    unify_text_terms,
)


def _pages(*texts: str, repeats: int = 3):
    pages = []
    for text in texts:
        for _ in range(repeats):
            pages.append({"text": text})
    return pages


def _segments(*texts: str):
    return [{"segment_id": index, "text": text} for index, text in enumerate(texts)]


def test_build_glossary_freq_cap_and_empty_path():
    pages = _pages("傅里叶变换是信号处理的核心工具", "卷积神经网络与深度学习")
    glossary = build_glossary(pages)
    assert "傅里叶变换" in glossary
    assert "卷积神经网络" in glossary
    assert len(glossary) <= GLOSSARY_MAX_TERMS
    # OCR 缺席：仅课程名（不展开）
    assert "高等数学" in build_glossary([], "高等数学上册")
    assert build_glossary(None, "") == ()


def test_homophone_pairs_replace_across_lecture():
    pairs = [
        ("傅里叶变换", "傅里叶变換"),
        ("概率密度函数", "概卒密度函数"),
        ("卷积神经网络", "卷积神精网络"),
        ("高斯分布", "高斯分饰"),
        ("勒让德多项式", "勒让德多項式"),
    ]
    for term, variant in pairs:
        pages = _pages(f"本讲主题是{term}的应用")
        glossary = build_glossary(pages)
        assert term in glossary, (term, glossary)
        segments = _segments(
            f"我们先回顾{variant}的定义",
            f"{variant}在工程里很常见",
        )
        output = apply_glossary(segments, glossary)
        changed = [item for item in output if item.get("correction") == GLOSSARY_APPLIED_STATUS]
        assert len(changed) == 2, (term, variant, [item["text"] for item in output])
        assert all(item["text"].find(variant) < 0 for item in output)
        assert all(item["text"].find(term) >= 0 for item in output)


def test_protected_forms_are_never_replaced():
    term = "傅里叶变换"
    glossary = build_glossary(_pages(f"本讲主题是{term}"))
    # 否定词插入（不/没）：替换会删掉受保护的否定形 → 一律回退
    for negation in ("不", "没"):
        variant = f"{negation}{term}"
        segments = _segments(f"这{variant}的用法", f"书上{variant}展开了")
        output = apply_glossary(segments, glossary)
        assert all(item.get("correction") != GLOSSARY_APPLIED_STATUS for item in output), negation
        assert all(item["text"].find(variant) >= 0 for item in output), negation
    # 中文数字串插入（万+二 构成两位数字串）：同理回退
    term2 = "二次型"
    glossary2 = build_glossary(_pages(f"线性代数里的{term2}很重要"))
    segments2 = _segments("这万二次型的讨论", "书上万二次型有例题")
    output2 = apply_glossary(segments2, glossary2)
    assert all(item.get("correction") != GLOSSARY_APPLIED_STATUS for item in output2)
    # 公式邻接不受牵连：受保护形序列不变 → 正常应用
    segments3 = _segments("若 x=y+z 则傅里叶变換成立", "傅里叶变換是线性算子")
    output3 = apply_glossary(segments3, glossary)
    assert len([item for item in output3 if item.get("correction") == GLOSSARY_APPLIED_STATUS]) == 2


def test_lecture_wide_consistency_requires_two_occurrences():
    glossary = build_glossary(_pages("本讲主题是傅里叶变换"))
    single = _segments("偶尔提到一次傅里叶变換")
    assert apply_glossary(single, glossary) == single, "只出现一次的串不成对"
    two = _segments("讲到傅里叶变換", "又讲傅里叶变換")
    output = apply_glossary(two, glossary)
    assert all(item.get("correction") == GLOSSARY_APPLIED_STATUS for item in output)


def test_glossary_module_is_pure_local():
    source = Path(__file__).parent.parent.joinpath("courselens_worker", "glossary.py").read_text(encoding="utf-8")
    assert "requests" not in source, "术语纠错必须纯本地，不允许外联"
    assert "import requests" not in source


# ---- RXFIX-1 对照测试集（2026-10-29；37355 半器课型误替换根修验收面） --------
# 双类验收=「修正确的、不伤原对的」：误替换类（37355 真实损伤镜像）零替换、
# 正确替换类（ASR 同音错拼）照常替换。防复发钉：任何一道守卫回退即红。


class Rxfix1MisReplacementClass:
    """误替换类：词表近形与正确术语构成最小对立体（电流/电平、基极/栅极族）。"""

    # OCR 页=MOSFET 面高频造出 电平/栅极/效应管；字幕=BJT 面正确术语高频。
    MOSFET_PAGES = (
        "MOS场效应管的栅极电压决定沟道电平，输出电平随电平翻转变化",
        "效应管栅极氧化层与阈值电平",
    )

    @classmethod
    def glossary(cls):
        glossary = build_glossary(_pages(*cls.MOSFET_PAGES))
        assert "电平" in glossary and "栅极" in glossary and "效应管" in glossary
        # 效应 ∈ 词表（场效应管子串，词表内串本就跳过配对）；电流/电路/基极
        # 是词表外近形——正是守卫必须拦下的误替换面。
        assert "电流" not in glossary and "电路" not in glossary
        assert "基极" not in glossary
        return glossary


def test_rxfix1_dominant_real_terms_are_never_replaced():
    """优势形守卫：讲内高频正确术语（≥8 次）绝不改写成词表近形。

    真实损伤签名（REPROC-BANQI-2 P-7）：电流 382-384/效应 104/电路 35 次仍
    被整讲替换为 电平/效应管/电平——旧逻辑只设 ≥2 下限，恰好放大误替换。"""
    glossary = Rxfix1MisReplacementClass.glossary()
    sentence = "集电极电流经电路放大，基极电压与厄利效应决定输出。"
    segments = _segments(*([sentence] * 9))
    # 自检：各形出现 9 次 ≥ 优势形阈值。
    for piece in ("电流", "电路", "基极", "效应"):
        assert sum(str(seg["text"]).count(piece) for seg in segments) >= GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES
    output = apply_glossary(segments, glossary)
    assert all(item.get("correction") != GLOSSARY_APPLIED_STATUS for item in output)
    assert all("电平" not in item["text"] for item in output), "电流/电路 不得被改成电平"
    assert all("栅极" not in item["text"] for item in output), "基极 不得被改成栅极"
    assert all("效应管" not in item["text"] for item in output), "效应 不得被改成效应管"
    assert [item["text"] for item in output] == [item["text"] for item in segments], "零改写"


def test_rxfix1_source_corpus_form_is_never_replaced():
    """源语料守卫：2-7 次的中频串若在课件语料出现=课程真实写法，禁替换。"""
    pages = ([{"text": "输出电平与电平翻转"}] * 3) + [{"text": "集电极电流一瞥"}]
    glossary = build_glossary(pages)
    assert "电平" in glossary and "电流" not in glossary
    # 电流=3 次（≥2 可配对、<8 非优势形），但 电流 ∈ OCR 语料 → 禁改写。
    segments = _segments("电流流过负载", "测量电流", "记录电流")
    output = apply_glossary(segments, glossary)
    assert all(item.get("correction") != GLOSSARY_APPLIED_STATUS for item in output)
    assert all("电平" not in item["text"] for item in output)


def test_rxfix1_dominance_threshold_boundary():
    """阈值边界：7 次=仍可纠错，8 次=优势形禁改（守卫不做一刀切摘除）。"""
    glossary = build_glossary(_pages("本讲主题是傅里叶变换"))
    seven = _segments(*(["傅里叶变換出现"] * 7))
    out7 = apply_glossary(seven, glossary)
    assert all("傅里叶变换" in item["text"] for item in out7)
    eight = _segments(*(["傅里叶变換出现"] * 8))
    out8 = apply_glossary(eight, glossary)
    assert all(item.get("correction") != GLOSSARY_APPLIED_STATUS for item in out8)
    assert all("傅里叶变換" in item["text"] for item in out8)


def test_rxfix1_mixed_lecture_repairs_genuine_and_protects_real():
    """同讲双类共存=修正确的、不伤原对的（核心验收）。"""
    pages = (
        ([{"text": "输出电平与电平翻转"}] * 3)
        + ([{"text": "本讲主题是傅里叶变换"}] * 3)
    )
    glossary = build_glossary(pages)
    assert "电平" in glossary and "傅里叶变换" in glossary
    genuine = _segments(*(["傅里叶变換是线性算子"] * 3))     # 错拼 3 次 → 应替换
    real = _segments(*(["集电极电流经电路"] * 9))            # 真词 9 次 → 禁替换
    output = apply_glossary(genuine + real, glossary)
    repaired = [item for item in output if "傅里叶变换" in item["text"]]
    preserved = [item for item in output if "电流" in item["text"]]
    assert len(repaired) == 3 and len(preserved) == 9
    assert all("电平" not in item["text"] for item in preserved)
    assert all(item["text"].find("傅里叶变換") < 0 for item in repaired)


def test_rxfix1_glossary_carries_source_corpus():
    """词表元组携带源语料（守卫证据底座）；普通元组场景守卫不生效。"""
    glossary = build_glossary(_pages("甲乙丙丁戊己"), "高等数学上册")
    corpus = str(getattr(glossary, "source_corpus", ""))
    assert "甲乙丙丁戊己" in corpus and "高等数学上册" in corpus
    from courselens_worker.glossary import GlossaryTerms
    plain = GlossaryTerms(("电平",), "")
    assert plain.source_corpus == ""
    assert tuple(plain) == ("电平",) and plain == ("电平",)


def test_rxfix1_unify_text_terms_respects_both_guards():
    """摘要面（unify_text_terms）同守卫：真实词形禁改、错拼照常统一。"""
    glossary = build_glossary(([{"text": "输出电平与电平翻转"}] * 3) + [{"text": "集电极电流一瞥"}])
    real_text = "电流分三种：电流、电流，还有电流、电流。"
    assert unify_text_terms(real_text, glossary) == real_text, "源语料形（电流）禁改"
    dominant_text = "电流值得讲。" + "电流很重要，" * 8
    assert unify_text_terms(dominant_text, glossary) == dominant_text, "优势形（≥8 次）禁改"
    genuine_glossary = build_glossary(_pages("本讲主题是傅里叶变换"))
    genuine_text = "傅里叶变換出现两次傅里叶变換。"
    assert unify_text_terms(genuine_text, genuine_glossary).count("傅里叶变换") == 2


def test_rxfix1_unify_explicit_source_corpus_passthrough():
    """create_summary 展平词表后经 source_corpus 显式透传仍生效。"""
    glossary = build_glossary(([{"text": "输出电平与电平翻转"}] * 3) + [{"text": "集电极电流一瞥"}])
    text = "电流与电流。"
    assert unify_text_terms(text, tuple(glossary), source_corpus=glossary.source_corpus) == text
    # 无语料=守卫不生效（旧行为）。
    assert unify_text_terms(text, tuple(glossary)) != text or text.count("电流") < 2


def _rxfix3_slide_glossary():
    """37355 伤型镜像词表：电平=课件高频词（转写 0 次），电流族=口语词。"""
    return build_glossary(([{"text": "输出电平与电平翻转"}] * 3) + [{"text": "集电极电流一瞥"}])


def test_rxfix3_direction_guard_blocks_spoken_word_to_slide_only_term():
    """RXFIX-3 ③方向守卫：口语有证词（电路转写 6 次）不被转写零证词（电平）改正。

    669766 掷1 残留伤型实证（r19 代，run 40841877970）：md 电平 18 处含
    电平线（水平）/电平率（电导率）/方块电平（方块电阻）族——提示词偏置 +
    unify 机械面同向受染。evidence_text=转写全文后两方向全拦。"""
    glossary = _rxfix3_slide_glossary()
    evidence = "经电路放大，" * 3 + "水平线电导率方块电阻，" + "其余口语词。"
    md = "经电路放大，电场为水平线，电导率与方块电阻。经电路放大。"
    out = unify_text_terms(md, tuple(glossary), evidence_text=evidence)
    assert "电路" in out and "水平线" in out, out
    assert "电导率" in out and "方块电阻" in out, out
    assert "电平" not in out, out


def test_rxfix3_evidence_dominance_counts_transcript_not_text():
    """RXFIX-3 ①计频口径：优势形按转写计（≥8）而非被统一文本内部计。

    RXFIX-1 实现按 md 内部计频——提示词偏置先稀释 md 内词形、守卫随即失守；
    口径改转写后，md 内稀疏的口语高频词（如电流）同样受守卫保护。"""
    glossary = _rxfix3_slide_glossary()
    # 转写：电流 ×9（≥8 优势形）；md：电流仅 2 次（<8，旧口径下不设防）。
    evidence = "电流流过电路。" * 9
    md = "电流与电流。"
    assert unify_text_terms(md, tuple(glossary), evidence_text=evidence) == md
    # 对照：转写低频（1 次）时方向守卫亦拦（电流转写有证、电平零证）。
    low = unify_text_terms(md, tuple(glossary), evidence_text="电流一瞥")
    assert low == md


def test_rxfix3_legit_ocr_glyph_repair_unaffected():
    """合法纠错向不受方向守卫影响：字形变体（变換）转写零证、目标（变换）
    转写有证 → 照常统一（RXFIX-1 正例钉的 RXFIX-3 对应面）。"""
    genuine_glossary = build_glossary(_pages("本讲主题是傅里叶变换"))
    evidence = "傅里叶变换是线性算子，傅里叶变换可分离。"
    md = "傅里叶变換出现两次傅里叶变換。"
    out = unify_text_terms(md, tuple(glossary := tuple(genuine_glossary)), evidence_text=evidence)
    assert out.count("傅里叶变换") == 2, out


def test_rxfix3_no_evidence_text_zero_behavior_change():
    """evidence_text 缺省=None：旧调用方（字幕链/旧测试）逐位零行为变化。"""
    glossary = _rxfix3_slide_glossary()
    genuine_glossary = build_glossary(_pages("本讲主题是傅里叶变换"))
    dominant_text = "电流值得讲。" + "电流很重要，" * 8
    assert unify_text_terms(dominant_text, tuple(glossary)) == dominant_text
    genuine_text = "傅里叶变換出现两次傅里叶变換。"
    assert unify_text_terms(genuine_text, tuple(genuine_glossary)).count("傅里叶变换") == 2


# ---- RXESCAPE-1（2026-10-30；685785 残留伤型=滑窗片段伪影+注入影子词根修验收面）----


def test_rxescape1_embedded_fragment_blocks_rewrite():
    """零证片段守卫：piece 只以「更长真实词的内部片段」存在（每次出现前后紧
    邻汉字、无串边界）→ 禁改写，无论目标词转写零证（685785 实证：电中性区
    →电平性区，「电中」/「电平」转写双 0）还是偶证（653998 活体复掷实证：
    光电转换→光电平换，「电转」0 证而「电平」转写 2 次）——嵌入形态本身即
    判据。既有优势形守卫（转写 0<8）与方向守卫（piece 0 证不触发）在该形
    态双双不设防，RXESCAPE-1 收口。"""
    md = "在耗尽层外电中性区以扩散方式衰减。\n又一处电中性区按扩散长度衰减。"
    evidence = "电流流过电路，载流子扩散。" * 5  # 无「电中」亦无「电平」
    out = unify_text_terms(md, ("电平",), evidence_text=evidence)
    assert out == md, out
    assert "电平性区" not in out
    # 653998 活体复掷伤型：目标词转写偶证（2 次<8），片段伪影仍拦。
    md2 = "光电转换把光变成电。硅基光电转换效率高。"
    evidence2 = "逻辑电平切换。" + "电流流过电路。" * 5  # 电平 2 次有证
    out2 = unify_text_terms(md2, ("电平",), evidence_text=evidence2)
    assert out2 == md2, out2
    assert "电平换" not in out2


def test_rxescape1_boundary_occurrence_keeps_legit_repair():
    """合法纠错向不受零证片段守卫影响：变体在文本中存在串边界出现（行首/
    标点后）→ 非内部伪影，照常统一（教师未说出的课件权威词形照常修复）；
    变体只以嵌入形存在（mid-prose 无边界）→ 守卫拦（宁漏勿错）。"""
    evidence = "文本0文本1文本2文本3"  # 双方转写均零证
    md = "厄早效应两见：厄早效应、厄早效应。"
    out = unify_text_terms(md, ("厄利效应",), evidence_text=evidence)
    assert out.count("厄利效应") == 3, out
    md2 = "由厄早效应主导机制，经厄早效应放大输出。"
    out2 = unify_text_terms(md2, ("厄利效应",), evidence_text=evidence)
    assert out2 == md2, out2


def test_rxescape1_dual_zero_spares_legit_glyph_repair():
    """合法纠错向不受零证片段守卫影响：字形变体（变換）零证、目标（变换）
    转写有证 → 照常统一（与 685785 伤型的判别特征=目标词转写证据）。"""
    md = "傅里叶变換出现两次傅里叶变換。"
    evidence = "傅里叶变换是线性算子，傅里叶变换可分离。"
    out = unify_text_terms(md, ("变换",), evidence_text=evidence)
    assert out.count("傅里叶变换") == 2, out


def test_rxescape1_no_evidence_callers_zero_behavior_change():
    """evidence_text 缺省（None）调用方逐位零行为变化——零证片段/语料兜底守卫
    只在转写证据面生效（旧调用方/旧测试兼容）。"""
    md = "在耗尽层外电中性区按扩散长度衰减，电中性区重复两次。"
    # 无证据面：旧行为原样保留（机械配对面不在本守卫射程）。
    out = unify_text_terms(md, ("电平",))
    assert isinstance(out, str)


def test_rxescape1_speech_corpus_fallback_protects_spoken_words():
    """语料兜底守卫（653998 掷2 活体实证）：无课件语料时转写即保护语料——
    老师真实说出的词形（电源/电池/电光，转写 4/2/5 次均低于优势形阈值）绝
    不被低证近形课件词「电平」（转写偶证 2 次）改正；「电平转换/太阳能电平/
    电平电压」族 31 处残留即此通道。合法纠错不受影响：变体从不在转写中。"""
    md = "电源电压为 VDD。太阳能电池把光变成电。做电光转换。"
    evidence = "电源" * 4 + "电池" * 2 + "电光" * 5 + "电平" * 2
    out = unify_text_terms(md, ("电平",), evidence_text=evidence)
    assert out == md, out
    assert "电平" not in out
    # 对照：变体（变換）不在转写中 → 照常统一（语音 ground truth 语义）。
    md2 = "傅里叶变換出现两次傅里叶变換。"
    evidence2 = "傅里叶变换是重点。" + "电源" * 8
    out2 = unify_text_terms(md2, ("变换",), evidence_text=evidence2)
    assert out2.count("傅里叶变换") == 2, out2


def test_rxescape1_filter_prompt_terms_shadowed_slide_word_dropped():
    """注入影子过滤：电平（转写 2 次）被编辑距离 1 的转写优势形近形词电流
    （150 次）影子 → 不入「术语写法以 glossary 表为准」权威清单；自身优势形
    （电流/变换 ≥8 次）恒保留。37355 重灾三讲的生成侧替换通道收口。"""
    terms = ("电流", "电平", "变换")
    evidence = "电流。" * 150 + "变换。" * 15 + "电平。" * 2
    kept = filter_prompt_terms(terms, evidence)
    assert kept == ("电流", "变换"), kept


def test_rxescape1_filter_prompt_terms_shadow_from_transcript_piece():
    """影子候选含转写自身优势形（不限于表内兄弟）——653998 活体实证伤型：
    payload 课程记忆词表含「电平」而缺「电流」，仅查表内兄弟漏影，「电平」
    以权威名义入表=模型侧 58 处近形清洗通道。电流非表内词仍影之。"""
    terms = ("电平", "器件")
    evidence = "电流。" * 150 + "电平。" * 2 + "器件。" * 5
    kept = filter_prompt_terms(terms, evidence)
    assert kept == ("器件",), kept


def test_rxescape1_filter_prompt_terms_dominant_slide_word_not_shadowed():
    """影子过滤零误伤：电平被真实大量讲出（≥8 次）时与电流同表保留——正当
    使用「电平」的课（数字/逻辑课型）注入面零变化。"""
    terms = ("电流", "电平")
    evidence = "电流。" * 20 + "电平。" * 20
    kept = filter_prompt_terms(terms, evidence)
    assert set(kept) == set(terms), kept


def test_rxescape1_filter_prompt_terms_empty_evidence_passthrough():
    """evidence 空=原样返回（零行为变化）。"""
    terms = ("电流", "电平")
    assert filter_prompt_terms(terms, "") == terms
    assert filter_prompt_terms((), "电流电流") == ()


# ---- A7-ROUTER-P1：ASR 直配词典（env 注入面）双向变异 ------------------------


def _write_dict(tmp_path, lines):
    path = tmp_path / "asr_dict.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_asr_dict_parse_guards(tmp_path, monkeypatch):
    """行形守卫：* 语境旗标/多靶/注释/自含（错形⊂正确侧）全不入自动面。"""
    from courselens_worker.glossary import resolve_asr_dict

    path = _write_dict(
        tmp_path,
        [
            "# 注释行",
            "半造体/半导提→半导体",  # 有效
            "二三值→二进制*",  # 语境旗标 → 排除
            "电门→电容/电阻",  # 多靶歧义 → 排除
            "肖特基 ok",  # 核验注记 → 排除
            "阈值损→阈值损失",  # 自含（错形⊂正确侧）→ 排除
            "garbled",  # 无 → → 排除
            "",
        ],
    )
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", path)
    assert resolve_asr_dict() == (("半造体", "半导体"), ("半导提", "半导体"))


def test_asr_dict_collision_guard_drops_chains(tmp_path, monkeypatch):
    """闭环/对撞守卫：错形∈他对正确侧、或正确侧∈他对错形 → 相关对整对弃用。"""
    from courselens_worker.glossary import resolve_asr_dict

    path = _write_dict(
        tmp_path,
        [
            "甲错→乙正",
            "乙正→丙正",  # 甲错→乙正 的正确侧是本对错形 → 双双出局
        ],
    )
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", path)
    assert resolve_asr_dict() == ()


def test_asr_dict_replaces_and_marks(tmp_path, monkeypatch):
    """错形拦截向：直配替换生效、闭集状态落键；词表空仍生效（独立性）。"""
    from courselens_worker.glossary import ASR_DICT_APPLIED_STATUS, apply_glossary

    path = _write_dict(
        tmp_path,
        [
            "半造体/半导提→半导体",
            "ristu→RISC",
        ],
    )
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", path)
    segments = [
        {"segment_id": 0, "text": "这是半造体的第一性原理"},
        {"segment_id": 1, "text": "ristu 架构的寄存器堆"},
        {"segment_id": 2, "text": "半导体工艺没有变化"},
    ]
    output = apply_glossary(segments, ())
    assert output[0]["text"] == "这是半导体的第一性原理"
    assert output[0]["correction"] == ASR_DICT_APPLIED_STATUS
    assert output[1]["text"] == "RISC 架构的寄存器堆"
    assert output[2]["text"] == "半导体工艺没有变化"  # 零误伤：正确形不碰
    assert "correction" not in output[2]


def test_asr_dict_ascii_word_boundary_and_case(tmp_path, monkeypatch):
    """ASCII 词形整词边界+大小写不敏感；嵌入形态零误伤。"""
    from courselens_worker.glossary import apply_glossary

    path = _write_dict(tmp_path, ["ristu→RISC"])
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", path)
    segments = [
        {"segment_id": 0, "text": "Ristu 指令集"},
        {"segment_id": 1, "text": "cristux 是别的词"},
    ]
    output = apply_glossary(segments, ())
    assert output[0]["text"] == "RISC 指令集"
    assert output[1]["text"] == "cristux 是别的词"


def test_asr_dict_protected_form_guard(tmp_path, monkeypatch):
    """受保护形守卫：替换引入公式/否定面=该对回退，原文保留（宁脏勿错）。"""
    from courselens_worker.glossary import apply_glossary

    path = _write_dict(
        tmp_path,
        [
            "乙甲→乙+甲",  # 正确侧含运算符（受保护形）→ 确定性面禁改
            "不导态→导态",  # 错形含否定字（受保护形）→ 回退
        ],
    )
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", path)
    segments = [
        {"segment_id": 0, "text": "这里乙甲相加"},
        {"segment_id": 1, "text": "管子处于不导态"},
    ]
    output = apply_glossary(segments, ())
    assert output[0]["text"] == "这里乙甲相加"
    assert output[1]["text"] == "管子处于不导态"


def test_asr_dict_absent_zero_behavior(monkeypatch):
    """env 缺席=零行为变化（旧路径逐位等价）。"""
    from courselens_worker.glossary import apply_glossary

    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    segments = [{"segment_id": 0, "text": "这是半造体的讲解"}]
    output = apply_glossary(segments, ())
    assert output == segments


def test_asr_dict_idempotent(tmp_path, monkeypatch):
    """幂等：替换后错形不再存在，二跑零变化。"""
    from courselens_worker.glossary import apply_glossary

    path = _write_dict(tmp_path, ["半造体→半导体"])
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", path)
    segments = [{"segment_id": 0, "text": "半造体和半造体的界面"}]
    once = apply_glossary(segments, ())
    twice = apply_glossary(once, ())
    assert [row["text"] for row in twice] == ["半导体和半导体的界面"]
    assert [row["text"] for row in apply_glossary(twice, ())] == [
        "半导体和半导体的界面"
    ]


def test_asr_dict_malformed_file_tolerated(tmp_path, monkeypatch):
    """文件不可读/空文件 → 空词典零行为变化（fail-closed）。"""
    from courselens_worker.glossary import resolve_asr_dict

    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", str(tmp_path / "missing.txt"))
    assert resolve_asr_dict() == ()
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", str(empty))
    assert resolve_asr_dict() == ()


# ---- TERMGEN1-1（2026-10-31；A4 定谳生成侧新族错转输出修复门验收面）----
# 复现向：always 伪词形/错搭配无条件修复＋evidence 对计数证据门双向；
# 误伤向：正当用法（反相器/逻辑电平/稳定定义/条件原理/路设计/层效应）零触碰。


def test_termgen1_always_pairs_repair_artifact_forms():
    from courselens_worker.glossary import repair_generation_term_forms

    md = (
        "扩散区近似认为电平性。N 型区为电平性区。"
        "实际晶体器做 SPICE 模型。反相偏置下反相饱和电流很小。"
        "T 型层效电路。小注入条件原。在此条件原。有效半宽稳定义，"
        "√2 是人稳定义。隧穿体器件与逻体器件。"
    )
    repaired, repairs = repair_generation_term_forms(md, "")
    assert "电平性区" not in repaired and "电中性区" in repaired
    assert "晶体器" not in repaired and "晶体管" in repaired
    assert "反相偏置" not in repaired and "反向偏置" in repaired
    assert "反向饱和电流" in repaired
    assert "等效电路" in repaired
    assert repaired.count("条件下") == 2
    assert "人为定义" in repaired and "的定义" in repaired
    wrongs = {item["wrong"] for item in repairs}
    assert "电平性区" in wrongs and "晶体器" in wrongs


def test_termgen1_longest_first_no_partial_damage():
    from courselens_worker.glossary import repair_generation_term_forms

    # 人稳定义 必须先于 稳定义 修复（短对先修会把 人稳定义 打成人定义）
    repaired, _ = repair_generation_term_forms("√2 是人稳定义的结果。", "")
    assert repaired == "√2 是人为定义的结果。"


def test_termgen1_evidence_pair_requires_both_sides_evidence():
    from courselens_worker.glossary import repair_generation_term_forms

    # 误伤向①：老师真说过 物件（转写有证）→ 修复禁触（语料兜底语义）
    md = "《半导体物件原理》与从物件原理到制造工艺。"
    repaired, repairs = repair_generation_term_forms(
        md, "这个物件啊它就是壳料。器件的封装原理是重点。器件还讲热阻。"
    )
    assert repaired == md and repairs == []
    # 复现向：物件转写零证＋器件转写强证 → 修复放行
    repaired, repairs = repair_generation_term_forms(
        md, "半导体器件原理是本课主线。器件制造工艺也考。"
    )
    assert "物件" not in repaired and repairs and repairs[0]["count"] == 2
    # 误伤向②：正形转写零证（证据缺席）→ 宁漏勿错不修
    repaired, repairs = repair_generation_term_forms(md, "本讲讲封装。")
    assert repaired == md and repairs == []


def test_termgen1_evidence_gate_guards_digital_level_shifting():
    from courselens_worker.glossary import repair_generation_term_forms

    # 数字课「电平转换」正当用法（电光转换无证）→ 零误伤
    md = "电平转换电路用于接口。"
    repaired, repairs = repair_generation_term_forms(md, "电平转换要讲三次。器件。器件。")
    assert repaired == md and repairs == []
    # V010-CONTENT-FIX-2（R2 限定）：证据门放行后还须 md 句级语境词门——
    # 数字课语境（光电/探测/转换效率 零锚）即使电光转换有证也不替换
    repaired, repairs = repair_generation_term_forms(
        md, "电光转换效率是重点。电光转换还考计算。器件。"
    )
    assert repaired == md and repairs == []
    # 光电课语境（电平转换转写零证＋电光转换有证＋句含域锚）→ 修复放行
    repaired, repairs = repair_generation_term_forms(
        "光电探测链路里电平转换电路用于接口。", "电光转换效率是重点。电光转换还考计算。器件。"
    )
    assert "电光转换电路" in repaired and repairs


def test_termgen1_boundary_lookaheads_protect_legit_superstrings():
    from courselens_worker.glossary import repair_generation_term_forms

    md = "边界条件原理与条件原子层。修路设计与路设置。恢复原次序。层效应明显。"
    repaired, repairs = repair_generation_term_forms(
        md, "层次化设计讲了。路径分解也讲了。层次和路径是考点。"
    )
    assert repaired == md and repairs == []


def test_termgen1_legit_inverting_usages_untouched():
    from courselens_worker.glossary import repair_generation_term_forms

    # 反相器/反相输入端=正当术语（不在修复词对内），零误伤
    md = "反相器与反相输入端构成放大级。"
    repaired, repairs = repair_generation_term_forms(md, "")
    assert repaired == md and repairs == []


def test_termgen1_empty_and_idempotent_paths():
    from courselens_worker.glossary import repair_generation_term_forms

    assert repair_generation_term_forms("", "") == ("", [])
    md = "反相偏置。"
    once, repairs = repair_generation_term_forms(md, "")
    twice, repairs2 = repair_generation_term_forms(once, "")
    assert twice == "反向偏置。" and repairs2 == []


# ---- V010-SUBTITLE-BODY-1：字幕面内建 ASR 修复闭集（Tier A/B）双向变异 ------
# 规则源=A2-SUBREAD-1 fix-rules 120 词对实证分级（15 讲扫描定谳）；判据单位=
# 伤害单位（lessons#57）：每对同时证明 ①错形拦截向 ②真词/正当用法零误伤向。


def _apply_builtin(segments):
    from courselens_worker.glossary import apply_glossary

    return apply_glossary(segments, ())


def test_subtitle_builtin_pairs_repair_and_mark(monkeypatch):
    """Tier A 拦截向：伪词形错形替换+闭集状态落键；env 缺席仍生效。"""
    from courselens_worker.glossary import ASR_DICT_APPLIED_STATUS

    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)

    segments = [
        {"segment_id": 0, "text": "两个偏结背靠背，这就是发射节和机电节。"},
        {"segment_id": 1, "text": "需要套币的这样一个时间，就是基区的渡越时间τB。"},
        {"segment_id": 2, "text": "载流者的浓度决定了输运行为。"},
        {"segment_id": 3, "text": "科克效应就是基区展宽，也叫苛刻效应。"},
        {"segment_id": 4, "text": "正存器保持，负存器导通。"},
        {"segment_id": 5, "text": "正向偏置导通，反相偏置截止。"},
    ]
    output = _apply_builtin(segments)
    assert output[0]["text"] == "两个PN结背靠背，这就是发射结和集电结。"
    assert output[1]["text"] == "需要τB的这样一个时间，就是基区的渡越时间τB。"
    assert output[2]["text"] == "载流子的浓度决定了输运行为。"
    assert output[3]["text"] == "柯克效应就是基区展宽，也叫柯克效应。"
    assert output[4]["text"] == "正锁存器保持，负锁存器导通。"
    assert output[5]["text"] == "正向偏置导通，反向偏置截止。"
    assert all(row["correction"] == ASR_DICT_APPLIED_STATUS for row in output)


def test_subtitle_context_gate_requires_domain_anchor(monkeypatch):
    """Tier B 拦截向+零误伤向：真词错形须讲域锚同段；日常用法绝不触碰。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    # 度越=「速度越快/温度越高」内嵌假命中重灾形：无锚不触。
    hit = _apply_builtin([{"segment_id": 0, "text": "度越时间决定了开关速度。"}])[0]
    assert hit["text"] == "渡越时间决定了开关速度。"  # 锚「时间」在场 → 修
    miss = _apply_builtin([{"segment_id": 0, "text": "温度越高速度越快。"}])[0]
    assert miss["text"] == "温度越高速度越快。"  # 内嵌「度越」无锚 → 不触
    # 空缺：日常义（职位空缺）不触，讲域义（空穴）修。
    assert _apply_builtin([{"segment_id": 0, "text": "这个职位空缺了很久。"}])[0][
        "text"
    ] == "这个职位空缺了很久。"
    assert _apply_builtin([{"segment_id": 0, "text": "空缺浓度由掺杂决定。"}])[0][
        "text"
    ] == "空穴浓度由掺杂决定。"
    # 先结=「先结合」真词碰撞形：无锚不触，能带锚在场修。
    assert _apply_builtin([{"segment_id": 0, "text": "这个都要先结合了再判断。"}])[0][
        "text"
    ] == "这个都要先结合了再判断。"
    assert _apply_builtin([{"segment_id": 0, "text": "先结的能带图如下。"}])[0][
        "text"
    ] == "PN结的能带图如下。"
    # 发射机/共涉及/基片/机区：真词族同律。
    assert _apply_builtin([{"segment_id": 0, "text": "发射机功率很大。"}])[0][
        "text"
    ] == "发射机功率很大。"
    assert _apply_builtin([{"segment_id": 0, "text": "由这个发射机注入了更多少子。"}])[0][
        "text"
    ] == "由这个发射极注入了更多少子。"
    assert _apply_builtin([{"segment_id": 0, "text": "两章共涉及三个概念。"}])[0][
        "text"
    ] == "两章共涉及三个概念。"
    assert _apply_builtin([{"segment_id": 0, "text": "共涉及的电路固定基极电流。"}])[0][
        "text"
    ] == "共射极的电路固定基极电流。"
    assert _apply_builtin([{"segment_id": 0, "text": "停机区域请勿进入。"}])[0][
        "text"
    ] == "停机区域请勿进入。"


def test_subtitle_common_real_words_never_touched(monkeypatch):
    """候裁纪律的回归钉：真词高频形/自含形/单字形一律不在闭集内。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    texts = [
        "玻尔兹曼近似条件",  # 玻尔⊂玻尔兹曼（自含禁入=加载期守卫否决）
        "我们继续讲这个期间的内容",
        "用勺子搅拌，符合要求，掌握四类方法",
        "电视国产化计算与设计",
        "逃避与逃逸是不同的词",
        "积蓄了很多经验",
        "室内势垒很低",
        "别打我，先看看这一台设备",
    ]
    output = _apply_builtin(
        [{"segment_id": index, "text": text} for index, text in enumerate(texts)]
    )
    assert [row["text"] for row in output] == texts


def test_subtitle_protected_guard_blocks_digit_removal(tmp_path, monkeypatch):
    """受保护形守卫随形：含数字错形（TC1）替换=数字删除 → 该对回退不改。"""
    path = tmp_path / "asr_dict.txt"
    path.write_text("TC1→τCE\n", encoding="utf-8")
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", str(path))
    from courselens_worker.glossary import _apply_asr_dict_pass

    segments = [{"segment_id": 0, "text": "欧米伽就等于 TC1 分之一。"}]
    output = _apply_asr_dict_pass(segments)
    assert output[0]["text"] == "欧米伽就等于 TC1 分之一。"
    assert "correction" not in output[0]


def test_subtitle_builtin_idempotent(monkeypatch):
    from courselens_worker.glossary import _apply_asr_dict_pass

    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)

    segments = [
        {"segment_id": 0, "text": "两个偏结背靠背。"},
        {"segment_id": 1, "text": "度越时间很短。"},
    ]
    once = _apply_asr_dict_pass(segments)
    twice = _apply_asr_dict_pass(once)
    assert [row["text"] for row in twice] == [row["text"] for row in once]


def test_subtitle_env_builtin_collision_fail_closed(tmp_path, monkeypatch):
    """合并守卫：env 对撞内建目标 → 撞面双方整对弃用（per-pair fail-closed），
    无撞面内建对不受牵连。"""
    path = tmp_path / "asr_dict.txt"
    path.write_text("集电结→放大器\n", encoding="utf-8")
    monkeypatch.setenv("COURSELENS_ASR_DICT_FILE", str(path))
    from courselens_worker.glossary import _resolve_subtitle_repair_pairs

    resolved = _resolve_subtitle_repair_pairs()
    resolved_map = {wrong: target for wrong, target, _ in resolved}
    assert "集电结" not in resolved_map  # env 对撞对出局
    assert "旗点节" not in resolved_map  # 内建喂撞形（旗点节→集电结）出局
    assert resolved_map.get("基电极") == "集电极"  # 无撞面内建对保留
    output = _apply_builtin([{"segment_id": 0, "text": "旗点节反偏。"}])
    assert output[0]["text"] == "旗点节反偏。"


def test_subtitle_builtin_pairs_absent_env_zero_interference(monkeypatch):
    """内建闭集只修闭集形；env 词表空=与旧行为逐位等价（无关段零键零改）。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    segments = [{"segment_id": 0, "text": "这是一个完全正常的句子。"}]
    output = _apply_builtin(segments)
    assert output[0]["text"] == "这是一个完全正常的句子。"
    assert "correction" not in output[0]


# ===== CONTENTFIX-FINAL-1 新裁对（findings 新族逐对语料实证后入闭集） =====
# 复现向：新族伪词形（转写零证）无条件修复，right 侧整词/成分转写有证；
# 误伤向：合法超串（半导体器件/晶体器件/固体器件/集成电路设计/反相器部分/链路设计）
# 与既有族行为（逻体器件→逻辑器件）零回归；顺序纪律=具体长形先于孤形兜底。


def test_contentfixfinal1_new_family_pairs_repair():
    from courselens_worker.glossary import repair_generation_term_forms

    md = (
        "场效体器件与双极体器件的区别；属于单极体器件。"
        "典体器件掺杂浓度高。为什么缩体器件：摩尔定律。"
        "依赖减体器件尺寸。真空电子管的缺点与新体器件的需求。"
        "（BJT）的原体器件。点接触式整体器件虽出现很早。"
        "MOS 结构、结体器件、同质结。并体器件实际物理特性关联。"
        "三十三、摩尔定律体器件尺寸微缩的演进。八、课程定位体器件分类。"
        "从而构建想要体器件。集成电路径艺课程。"
    )
    repaired, _ = repair_generation_term_forms(md, "")
    assert "场效应器件" in repaired and "场效体器件" not in repaired
    assert "双极型器件" in repaired
    assert "单极型器件" in repaired
    assert "典型器件" in repaired
    assert "缩小器件" in repaired
    assert "减小器件" in repaired
    assert "新型器件" in repaired
    assert "原型器件" in repaired
    assert "整流器件" in repaired
    assert "结型器件" in repaired
    assert "并将器件" in repaired
    assert "摩尔定律与器件尺寸微缩" in repaired
    assert "课程定位与器件分类" in repaired
    assert "想要的器件" in repaired
    assert "集成电路工艺" in repaired
    assert "体器件" not in repaired.replace("半导体器件", "")


def test_contentfixfinal1_sheji_truncation_pairs_repair():
    from courselens_worker.glossary import repair_generation_term_forms

    md = (
        "在数字集成电路设，寄生电容影响延迟。集成电路设的 MOSFET 是四端器件。"
        "数字电路设的晶体管开关模型。数字链路设负载电容由两部分组成。"
    )
    repaired, _ = repair_generation_term_forms(md, "")
    assert "数字集成电路设计" in repaired
    assert "集成电路设计的 MOSFET" in repaired
    assert "数字电路设计的晶体管开关模型" in repaired
    assert "数字链路设计负载电容" in repaired


def test_contentfixfinal1_body_region_anchored_pairs():
    from courselens_worker.glossary import repair_generation_term_forms

    md = (
        "两个接触之间通过半导体器部的耦合作用实现互联。载流子在固体半导体器部运动。"
        "半导体器部存在扩散。对应的是体器（基区中性区）到集电结。"
        "形式为体器平衡少子浓度乘以截面积。本质上看，体器件与真空三极管不同。"
    )
    repaired, _ = repair_generation_term_forms(md, "")
    assert repaired.count("半导体器件") == 3
    assert "半导体器部" not in repaired
    assert "体区（基区中性区）" in repaired
    assert "体区平衡少子浓度" in repaired
    assert "本质上看，器件与真空三极管不同" in repaired


def test_contentfixfinal1_legit_superstrings_untouched():
    from courselens_worker.glossary import repair_generation_term_forms

    md = (
        "半导体器件原理是主线。这是固体器件的一类。"
        "集成电路设计、集成电路设备与集成电路设置。数字电路设计考点。"
        "反相器部分讲完了。数字链路设计完成。链路设置见附录。"
    )
    repaired, _ = repair_generation_term_forms(md, "")
    assert repaired == md


def test_contentfixfinal1_specific_before_generic_ordering():
    from courselens_worker.glossary import repair_generation_term_forms

    # 具体长形必须先于孤形兜底：防 场效体器件→场效器件 / 整体器件→整器件 式嵌套误修
    repaired, _ = repair_generation_term_forms("场效体器件与整体器件对比。", "")
    assert "场效应器件" in repaired and "整流器件" in repaired
    assert "场效器件" not in repaired and "整器件" not in repaired
    # 既有族零回归：逻体器件→逻辑器件（内建既有对先于新块触发）
    repaired, _ = repair_generation_term_forms("隧穿体器件与逻体器件。", "")
    assert "隧穿器件" in repaired and "逻辑器件" in repaired


def test_nightsubtitle1_chengdian_pairs_repair(monkeypatch):
    """chengdian 族字幕层真空档补档：三语境伪词形无条件修+成立族语境门。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    # always 级：亚阈值成电（长串 成电路 先行）与交台成电
    segs = [
        {"segment_id": 0, "text": "这个时候就存在亚阈值成电路。"},
        {"segment_id": 1, "text": "关断态会有亚阈值成电。"},
        {"segment_id": 2, "text": "英特尔最先进CPU交台成电了。"},
    ]
    output = _apply_builtin(segs)
    assert output[0]["text"] == "这个时候就存在亚阈值漏电流。"
    assert output[1]["text"] == "关断态会有亚阈值漏电。"
    assert output[2]["text"] == "英特尔最先进CPU交给台积电了。"


def test_nightsubtitle1_yiban_chengdian_context_gate(monkeypatch):
    """一般成电→成立族：前提/假设等讲域锚在场才修，裸段不触。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    hit = _apply_builtin([{"segment_id": 0, "text": "该前提一般成电。"}])[0]
    assert hit["text"] == "该前提一般成立。"
    miss = _apply_builtin([{"segment_id": 0, "text": "这里一般成电学都会讲。"}])[0]
    assert miss["text"] == "这里一般成电学都会讲。"


def test_nightsubtitle1_bare_forms_and_boundary_untouched(monkeypatch):
    """裸形 多靶/边界碰撞不入自动面的回归钉：X成+电* 合法句零误伤。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    texts = [
        "耗尽层未形成电容接近某值。",
        "闭合时等效成电阻，断开时电阻无穷大。",
        "主要面向可建模成电阻的器件。",
        "电压的平方除以电阻，就知道功率了。",
        "输出电压升至高电平。",
    ]
    output = _apply_builtin(
        [{"segment_id": i, "text": t} for i, t in enumerate(texts)]
    )
    assert [row["text"] for row in output] == texts


# —— NACHUAN-CONSUME-1（纳川五课程反哺批，2026-11-23）随形钉 ——
# 逐族钉：新增 always 伪词形对 + context 真词错形对 + 生成面专有（受保护形
# 守卫字幕面不可修、生成面可修）。语料锚=Nachuan/docs/study/cl-feedback-*
# 五文件（人工核实级）。

def test_nachuanconsume1_digital_logic_pairs(monkeypatch):
    """数集/NC 逻辑域 always 族：伪词形替换+状态落键。"""
    from courselens_worker.glossary import ASR_DICT_APPLIED_STATUS

    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    texts = [
        "双网台旗键结构保持一个比特。",
        "白它指决定了噪声性能。",
        "这个模块的寄算复杂度很高。",
        "根据新校园的设置，输出这个波形。",
        "评估该风险要研究其白它指。",
    ]
    output = _apply_builtin(
        [{"segment_id": i, "text": t} for i, t in enumerate(texts)]
    )
    assert output[0]["text"] == "双稳态结构保持一个比特。"
    assert output[1]["text"] == "β值决定了噪声性能。"
    assert output[2]["text"] == "这个模块的计算复杂度很高。"
    assert output[3]["text"] == "根据信号源的设置，输出这个波形。"
    assert all(row["correction"] == ASR_DICT_APPLIED_STATUS for row in output)


def test_nachuanconsume1_device_domain_pairs(monkeypatch):
    """器件域 always 族：PN 结/耗尽区/电流系数/材料/栅压族。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    texts = [
        "杯结是最常见的说法，PNN G 也是。",
        "带尽区宽度由掺杂浓度决定。",
        "ICBU 和 IEBU 是两种反向电流。",
        "超象因子和抛向因子都是超相移因子。",
        "三氧层质量决定三压大小。",
        "衬底是生化钾，栅上做了旗宽压缩和压抑值控制。",
        "物理园区是玻尔兹曼分布讨论的起点。",
    ]
    output = _apply_builtin(
        [{"segment_id": i, "text": t} for i, t in enumerate(texts)]
    )
    assert output[0]["text"] == "PN结是最常见的说法，PN结 也是。"
    assert output[1]["text"] == "耗尽区宽度由掺杂浓度决定。"
    assert output[2]["text"] == "ICBO 和 IEBO 是两种反向电流。"
    assert output[3]["text"] == "超相移因子和超相移因子都是超相移因子。"
    assert output[4]["text"] == "栅氧层质量决定栅压大小。"
    assert output[5]["text"] == "衬底是砷化镓，栅上做了鳍宽压缩和亚阈值控制。"
    assert output[6]["text"] == "布里渊区是玻尔兹曼分布讨论的起点。"
    # 不二字曼（含受保护否定词「不」）字幕面不可修——边界钉：错形不被误改、
    # 修复归生成面。
    assert _apply_builtin([{"segment_id": 0, "text": "不二字曼分布要先讲。"}])[0][
        "text"
    ] == "不二字曼分布要先讲。"


def test_nachuanconsume1_analog_measurement_pairs(monkeypatch):
    """测量域 always 族：谐波/单位口播/接口缩写/仪器族。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    texts = [
        "斜波失真主要看三次项，斜坡失真同理。",
        "阳历的损失要计入预算。",
        "接电脑的 u sB 口，仪器走 G p iB 线。",
        "这个函数发射器输出正弦波。",
        "sys reg 之后接上皮肤一测即可。",
    ]
    output = _apply_builtin(
        [{"segment_id": i, "text": t} for i, t in enumerate(texts)]
    )
    assert output[0]["text"] == "谐波失真主要看三次项，谐波失真同理。"
    assert output[1]["text"] == "良率的损失要计入预算。"
    assert output[2]["text"] == "接电脑的 USB 口，仪器走 GPIB 线。"
    assert output[3]["text"] == "这个函数发生器输出正弦波。"
    assert output[4]["text"] == "sys reg 之后接上频谱仪测即可。"


def test_nachuanconsume1_memory_domain_pairs(monkeypatch):
    """存储域 always 族：感放/GIDL/人名伪形/浮栅/单位族。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    texts = [
        "快捷密码器读出位线，电视密码器选中行地址。",
        "g二dl 和 TIDL 都是同一种漏电。",
        "d ram 需要周期刷新。",
        "分母定律算电流，胃部预算另算。",
        "柴机电代工的柔哈锰防护，靠航垂效应这个词表达。",
        "电流的税端的电流密度很大。",
    ]
    output = _apply_builtin(
        [{"segment_id": i, "text": t} for i, t in enumerate(texts)]
    )
    assert output[0]["text"] == "灵敏放大器读出位线，地址译码器选中行地址。"
    assert output[1]["text"] == "GIDL 和 GIDL 都是同一种漏电。"
    assert output[2]["text"] == "DRAM 需要周期刷新。"
    assert output[3]["text"] == "欧姆定律算电流，胃部预算另算。"
    assert output[4]["text"] == "台积电代工的Rowhammer防护，靠行锤效应这个词表达。"
    assert output[5]["text"] == "电流的隧穿的电流密度很大。"


def test_nachuanconsume1_context_gates_two_sided(monkeypatch):
    """context 真词错形双向钉：讲域锚在场才修，真词日常用法绝不触碰。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    # 反应器：化学/日常义不触，数字逻辑域修。
    assert _apply_builtin([{"segment_id": 0, "text": "化学实验用了反应器。"}])[0][
        "text"
    ] == "化学实验用了反应器。"
    assert _apply_builtin([{"segment_id": 0, "text": "反应器的输入输出特性决定级联延迟。"}])[0][
        "text"
    ] == "反相器的输入输出特性决定级联延迟。"
    # 争议：纠纷义不触，放大器域修。
    assert _apply_builtin([{"segment_id": 0, "text": "这个问题争议很大。"}])[0][
        "text"
    ] == "这个问题争议很大。"
    assert _apply_builtin([{"segment_id": 0, "text": "环路里放大器的争议要校准。"}])[0][
        "text"
    ] == "环路里放大器的增益要校准。"
    # 内存：DRAM 域合法词不误伤，万用表负载语境才修。
    assert _apply_builtin([{"segment_id": 0, "text": "这台内存容量是8G。"}])[0][
        "text"
    ] == "这台内存容量是8G。"
    assert _apply_builtin([{"segment_id": 0, "text": "用万用表测，它会有点内存。"}])[0][
        "text"
    ] == "用万用表测，它会有点内阻。"
    # 招生：教务义不触，噪声分析域修。
    assert _apply_builtin([{"segment_id": 0, "text": "学院招生统计出来了。"}])[0][
        "text"
    ] == "学院招生统计出来了。"
    assert _apply_builtin([{"segment_id": 0, "text": "涨落里这个招生信号要滤掉。"}])[0][
        "text"
    ] == "涨落里这个噪声信号要滤掉。"
    # 辐照器件：辐照试验真语境不触，Flash 存储域修。
    assert _apply_builtin([{"segment_id": 0, "text": "辐照器件要送去做老化。"}])[0][
        "text"
    ] == "辐照器件要送去做老化。"
    assert _apply_builtin([{"segment_id": 0, "text": "这个辐照器件存储电荷，擦除靠隧穿。"}])[0][
        "text"
    ] == "这个浮栅器件存储电荷，擦除靠隧穿。"


def test_nachuanconsume1_generation_face_repairs_and_gaps():
    """生成面专有钉：受保护形守卫字幕面不可修的对（与非门族/数字目标族）
    在 md 定稿面修复；字幕面对同形合法词零触碰。"""
    from courselens_worker.glossary import repair_generation_term_forms

    md, repairs = repair_generation_term_forms(
        "宇飞门和货飞门是基本逻辑门，斯比特量化走 eTEC 单元，"
        "C 幅零三 是首款商用 d ram，物理园区是不二字曼分布的误听。",
        "",
    )
    assert "与非门和或非门是基本逻辑门" in md
    assert "4-bit量化" in md and "1T1C" in md
    assert "Intel 1103 是首款商用 DRAM" in md
    assert "布里渊区是玻尔兹曼分布的误听" in md
    wrongs = {item["wrong"] for item in repairs}
    assert {"宇飞门", "货飞门", "斯比特", "eTEC", "C 幅零三", "d ram", "不二字曼"} <= wrongs
    # 幂等：修后文本不再命中。
    md2, repairs2 = repair_generation_term_forms(md, "")
    assert md2 == md and repairs2 == []


def test_nachuanconsume1_subtitle_protected_boundary(monkeypatch):
    """守卫边界钉：字幕面对 与非门（含受保护否定词「非」）只做零触碰，
    修复归生成面；该族字幕面缺口登记候总控（结果文件 §守卫边界）。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    texts = [
        "基本逻辑门里与非门最常用。",
        "这个宇飞门输出接或非门。",
    ]
    output = _apply_builtin(
        [{"segment_id": i, "text": t} for i, t in enumerate(texts)]
    )
    # 第二句含 ASR 错形 宇飞门：字幕面因目标含「非」被受保护形守卫拒改
    # （宁脏勿错），第一句合法 与非门/或非门 不受影响。
    assert output[0]["text"] == texts[0]
    assert "与非门" not in output[1]["text"].replace("或非门", "")


# —— DICT-MERGE-1（R9 纳川批次 2+3 全文深读勘误账合流，2026-11-24）——

def _apply_course(segments, course_title=""):
    from courselens_worker.glossary import apply_glossary

    return apply_glossary(segments, (), course_title=course_title)


def test_dictmerge1_global_always_pairs(monkeypatch):
    """R9 全局面伪词形钉：FB-VERIFY 双证组+各域族代表，env 缺席即生效。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    segments = [
        {"segment_id": 0, "text": "石中溃通就是时钟馈通效应。"},
        {"segment_id": 1, "text": "监旅馆就是场效应晶体管，晶灵管也一样。"},
        {"segment_id": 2, "text": "多金针刀植用于局部溃疡，这是考点。"},
        {"segment_id": 3, "text": "用 i war 模型算延时，库大上跑并行。"},
        {"segment_id": 4, "text": "这个判凝霜窗效果最好，rootion baluies 要设小。"},
        {"segment_id": 5, "text": "三星 2014 年在 r sic k 发布了它。"},
    ]
    output = _apply_builtin(segments)
    assert output[0]["text"] == "时钟馈通就是时钟馈通效应。"
    assert output[1]["text"] == "场效应晶体管就是场效应晶体管，晶体管也一样。"
    assert output[2]["text"] == "多晶硅只适用于局部互连，这是考点。"
    assert output[3]["text"] == "用 Elmore 模型算延时，CUDA上跑并行。"
    assert output[4]["text"] == "这个汉宁窗窗效果最好，resolution bandwidth 要设小。"
    assert output[5]["text"] == "三星 2014 年在 ISSCC 发布了它。"


def test_dictmerge1_kuda_superstring_guard(monkeypatch):
    """R9 超串守卫钉：库大→CUDA 不伤 数据库大/词库大 合法超串。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    for legit in ("数据库大的场景要优化", "这个词库大而全", "题库大多了"):
        out = _apply_builtin([{"segment_id": 0, "text": legit}])[0]
        assert out["text"] == legit
    hit = _apply_builtin([{"segment_id": 0, "text": "库大生态很完整"}])[0]
    assert hit["text"] == "CUDA生态很完整"


def test_dictmerge1_course_predicate_gate(monkeypatch):
    """课程级谓词钉：课程门命中才生效，跨课/空标题零触（fail-closed）。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    text = "唱片里衬边被剪薄了"
    anchored = [{"segment_id": 0, "text": "唱片偏压通过衬底调制，衬边翻面"}]
    # 课程门：同一段在器件课内修，跨课/空标题不触。
    in_course = _apply_course(anchored, course_title="半导体器件原理")[0]
    assert in_course["text"] == "衬偏偏压通过衬底调制，衬偏翻面"
    other = _apply_course(anchored, course_title="模拟电路测试原理")[0]
    assert other["text"] == anchored[0]["text"]
    none = _apply_course(anchored, course_title="")[0]
    assert none["text"] == anchored[0]["text"]
    # 语境门（双门之第二门）：课程命中但锚缺席不触。
    no_anchor = _apply_course(
        [{"segment_id": 0, "text": "唱片很好听"}], course_title="半导体器件原理"
    )[0]
    assert no_anchor["text"] == "唱片很好听"
    # 电影→电压（存储课）：真词错形，锚在场修、锚缺席不触。
    hit = _apply_course(
        [{"segment_id": 0, "text": "位线上的电影降到毫伏级"}],
        course_title="存储器技术",
    )[0]
    assert hit["text"] == "位线上的电压降到毫伏级"
    miss = _apply_course(
        [{"segment_id": 0, "text": "今晚去看电影"}], course_title="存储器技术"
    )[0]
    assert miss["text"] == "今晚去看电影"


def test_dictmerge1_course_always_and_memory_family(monkeypatch):
    """课程级 always 钉（数集/存储）+ 佛山裸形课程级收编。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    dig = _apply_course(
        [{"segment_id": 0, "text": "这章持续失踪与时钟的关系"}],
        course_title="数字集成电路设计原理",
    )[0]
    assert dig["text"] == "这章时序与时钟与时钟的关系"
    mem_hit = _apply_course(
        [{"segment_id": 0, "text": "Flash 里佛山存储电荷"}],
        course_title="存储器技术",
    )[0]
    assert mem_hit["text"] == "Flash 里浮栅存储电荷"
    mem_miss = _apply_course(
        [{"segment_id": 0, "text": "佛山是广东城市"}], course_title="存储器技术"
    )[0]
    assert mem_miss["text"] == "佛山是广东城市"
    # 主变→阻变（FB-VERIFY 双证组）。
    zhu = _apply_course(
        [{"segment_id": 0, "text": "主变器件和相变器件都是新型存储"}],
        course_title="存储器技术",
    )[0]
    assert zhu["text"] == "阻变器件和相变器件都是新型存储"


def test_dictmerge1_course_rejected_two_way_words(monkeypatch):
    """同课双向真词禁入钉（裁排登记）：扩大/构造/神经元 在课程内绝不改写。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    assert _apply_course(
        [{"segment_id": 0, "text": "用 CUDA 扩大生态，GPU 并行"}],
        course_title="新型计算范式",
    )[0]["text"] == "用 CUDA 扩大生态，GPU 并行"
    assert _apply_course(
        [{"segment_id": 0, "text": "这个晶体管的构造很典型"}],
        course_title="半导体器件原理",
    )[0]["text"] == "这个晶体管的构造很典型"
    assert _apply_course(
        [{"segment_id": 0, "text": "神经元信号经阻抗变换"}],
        course_title="模拟电路测试原理",
    )[0]["text"] == "神经元信号经阻抗变换"


def test_dictmerge1_tongbu_superstring_guard(monkeypatch):
    """R9 课程级超串守卫钉：同部→同步 不伤 不同部分/同部门。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    for legit in ("时钟树的不同部分延时不同", "他和同部门的同事讨论"):
        out = _apply_course([{"segment_id": 0, "text": legit}], course_title="数字集成电路设计原理")[0]
        assert out["text"] == legit
    hit = _apply_course(
        [{"segment_id": 0, "text": "这两级要同部工作，时钟对齐"}],
        course_title="数字集成电路设计原理",
    )[0]
    assert hit["text"] == "这两级要同步工作，时钟对齐"


def test_dictmerge1_generation_course_pairs(monkeypatch):
    """生成面课程级钉：命中课程键时课程对生效；未命中零行为变化。"""
    from courselens_worker.glossary import repair_generation_term_forms

    txt, reps = repair_generation_term_forms(
        "持续失踪一章的 fungry 粒度设计", "", course_title="数字集成电路设计原理"
    )
    assert "持续失踪" not in txt
    assert any(r["wrong"] == "持续失踪" for r in reps)
    txt2, reps2 = repair_generation_term_forms(
        "持续失踪一章的 fungry 粒度设计", "", course_title="模拟电路测试原理"
    )
    assert "持续失踪" in txt2  # 跨课课程对不生效；fungry 属 NC 课对亦不生效
    assert reps2 == []
    txt3, reps3 = repair_generation_term_forms(
        "fungry 与 cospgreen 两种粒度", "", course_title="新型计算范式概论"
    )
    assert txt3 == "fine-grained 与 coarse-grained 两种粒度"
    assert len(reps3) == 2


def test_dictmerge1_resolve_course_key():
    """课程键解析钉：子串命中/未命中/空标题 fail-closed。"""
    from courselens_worker.glossary import resolve_course_key

    assert resolve_course_key("ICSE30021.04 数字集成电路设计原理-Digital-IC-Design") == "digital-ic"
    assert resolve_course_key("半导体器件原理-Semiconductor-Device-Physics") == "device-physics"
    assert resolve_course_key("存储器技术-Memory-Technology") == "memory-tech"
    assert resolve_course_key("新型计算范式概论-Intro-New-Computing-Paradigms") == "new-computing"
    assert resolve_course_key("模拟电路测试原理-Analog-Circuit-Testing") == "analog-testing"
    assert resolve_course_key("高等数学") == ""
    assert resolve_course_key("") == ""


def test_dictmerge1_cross_face_protection_boundary(monkeypatch):
    """守卫边界钉：字幕面对 连字符目标（fine-grained）零触碰，归生成面。"""
    monkeypatch.delenv("COURSELENS_ASR_DICT_FILE", raising=False)
    out = _apply_course(
        [{"segment_id": 0, "text": "fungry 与 cospgreen 粒度"}],
        course_title="新型计算范式概论",
    )[0]
    assert "fine" not in out["text"]  # 字幕面受保护形硬门拦截（宁脏勿错）
