"""字幕术语纠错·规则版（N5A-P3）：课程词表的确定性后处理，零 token、零外联。

词表来自本讲课件 OCR 文本的高频中文术语（2-8 字、词频≥3、封顶 200 词），
OCR 缺席时只退课程名。字幕里与词表词编辑距离≤1 的错拼变体——不在词表、
不触发受保护形、全讲出现≥2 次——整讲统一替换回词表词（讲内一致性优先），
被改写的段落标记闭集校对状态 ``applied-glossary``。无证据不成对、不替换。

RXFIX-1（2026-10-29，37355 半器课型误替换根修）加两道准入守卫：讲内
「优势形」（≥GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES 次=本讲真实词形）与
「源语料保护形」（课件 OCR/课程名语料含该串=课程权威写法）一律不按错拼
变体处理——修正确的、不伤原对的（真实损伤签名：电流→电平/电路→电平/
效应→效应管/基极→栅极整讲系统性改写）。
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

GLOSSARY_MAX_TERMS = 200
GLOSSARY_MIN_FREQ = 3
GLOSSARY_APPLIED_STATUS = "applied-glossary"
# A7-ROUTER-P1（2026-10-31，课程字幕细读修复路由拍一）：ASR 直配词典注入面。
# 行形=「错形1/错形2→正确」；``#`` 注释行与空行跳过；正确侧带 ``*``（A3
# 分级约定的语境分派旗标）、多靶（第二个 →）、任意侧为空 → 该行不入自动
# 面（fail-closed）。与 TERM_GLOSSARY_FILE 同源同权：操作员人工分级的高置
# 信闭集（错形在本课域无合法用法才入），零词表证据链依赖（词表空仍生效）。
ASR_DICT_ENV = "COURSELENS_ASR_DICT_FILE"
ASR_DICT_APPLIED_STATUS = "applied-asr-dict"
_ASR_DICT_SPLIT = "→"
# 纯 ASCII 词形（字母/数字/空格/省字号/连字符）：按整词边界、大小写不敏感
# 替换（防 "rub" 命中 "Rubby" 内部）；含 CJK 或其他字符的错形按精确串替换。
_ASR_ASCII_FORM_RE = re.compile(r"[A-Za-z0-9 .'\-]+")
# SUBTITLE-DEEP-1：术语闭集的运行时注入面。课程术语表可经 job payload 的可选
# ``glossary`` 键（客户端接线留桩，缺省缺席=旧行为）或操作员环境变量文件
# （每行一词）进入术语位深校对与热词文件；两者都缺席时术语层整体跳过。
TERM_GLOSSARY_ENV = "COURSELENS_TERM_GLOSSARY_FILE"
_MIN_TERM_CHARS = 2
_MAX_TERM_CHARS = 8
_EDIT_RADIUS = 1
_MIN_VARIANT_OCCURRENCES = 2
# RXFIX-1（2026-10-29，37355 半器课型术语系统性误替换根修）：讲内「优势形」
# 守卫阈值。实测损伤签名=正确术语在讲内高频（电流 382-384/电路 35/效应
# 104 次仍被整讲替换成词表近形），而合法错拼变体通常 ≤3 次；讲内 ≥8 次的
# 形即本讲真实词形，编辑距离再近也绝不改写（宁漏勿错=本模块既有哲学，
# 错误替换的代价远高于漏纠：一次误替换毁整讲物理语义）。
GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES = 8
# RXESCAPE-1（2026-10-30，685785 残留伤型根修）：提示词注入面近形影子过滤比
# ——低证课件词自身转写 <8 次且存在编辑距离 ≤1 的转写优势形近形词（≥8 次且
# ≥4 倍于己）时不入「术语写法以 glossary 表为准」权威清单（37355 实证：
# 电平〔转写 2 次〕vs 电流〔150 次〕同表注入=模型侧近形「规范化」偏置通道；
# 4 倍比与优势形阈值同源，宁漏勿错）。
_GLOSSARY_PROMPT_SHADOW_RATIO = 4
_TERM_RE = re.compile(r"[\u4e00-\u9fa5]{2,8}")
# 高频停用串闭集：OCR 页眉页脚与常见虚词组合，不进词表。
_STOPWORDS = frozenset({
    "的了的", "一个", "我们", "你们", "他们", "这个", "那个", "什么", "可以",
    "就是", "但是", "然后", "所以", "因为", "如果", "现在", "时候", "这样",
    "没有", "不是", "一下", "大家", "自己", "这个", "那么", "这些", "那些",
    "第几讲", "上一页", "下一页", "第一页", "课件", "讲义", "第页共",
})


class GlossaryTerms(tuple):
    """词表元组 + 源语料证据底座（RXFIX-1）。

    行为与普通元组逐位兼容（``in``/迭代/``==()`` 全不变）；多携带一个
    ``source_corpus``=构造词表时的全部源文本（课件 OCR 页文本+课程名）。
    配对侧用它做「源语料保护形」守卫：出现在课件语料里的串=课程真实
    写法，绝不是错拼变体。普通元组（payload/env 词表、旧调用方、测试）
    无此属性 → 守卫不生效 → 零行为变化。
    """

    source_corpus: str = ""

    def __new__(cls, terms, source_corpus: str = "") -> "GlossaryTerms":
        self = super().__new__(cls, terms)
        self.source_corpus = str(source_corpus or "")
        return self


def _run_substring_counts(text: str, counts: Counter, *, min_freq: int | None = None) -> None:
    """中文串内滑窗枚举 2-8 字子串并计数（术语不一定是分词边界）。"""
    for run in re.findall(r"[\u4e00-\u9fa5]{2,40}", str(text or "")):
        size = len(run)
        for length in range(_MIN_TERM_CHARS, min(_MAX_TERM_CHARS, size) + 1):
            for start in range(0, size - length + 1):
                counts[run[start:start + length]] += 1


def build_glossary(pages: list[dict[str, Any]] | None, course_title: str = "") -> tuple[str, ...]:
    """从课件页 OCR 文本构造课程词表；OCR 缺席时退课程名（不展开）。

    频次≥3 的子串入候选，依（频次↓、长度↓、字典序）排序后封顶。刻意不做
    包含剪枝：重复句式语料里「上下文短语」与「真术语」频次难分，剪枝会误杀
    真术语；多留重叠候选只影响词表体积（封顶 200），不影响配对安全性——
    配对还要求变体全讲出现≥2 次且不触发受保护形。

    RXFIX-1：返回 GlossaryTerms（附 source_corpus=全部页文本+课程名），
    配对侧据此拦截「源语料保护形」与「讲内优势形」，根修最小对立体误替换
    （电流→电平/基极→栅极族）。
    """
    corpus_parts: list[str] = [str(course_title or "")] if str(course_title or "").strip() else []
    counts: Counter = Counter()
    for page in pages or []:
        page_text = str((page or {}).get("text") or "")
        corpus_parts.append(page_text)
        _run_substring_counts(page_text, counts)
    candidates = [
        term for term, freq in counts.items()
        if freq >= GLOSSARY_MIN_FREQ and term not in _STOPWORDS
    ]
    if not candidates:
        # 课程名兜底：整串术语（滑窗取最长若干，不做频次门槛）
        title_counts: Counter = Counter()
        _run_substring_counts(course_title, title_counts)
        candidates = [term for term in title_counts if term not in _STOPWORDS]
    candidates.sort(key=lambda term: (-counts[term], -len(term), term))
    return GlossaryTerms(candidates[:GLOSSARY_MAX_TERMS], "\n".join(corpus_parts))


def _source_corpus(glossary: tuple[str, ...]) -> str:
    """词表的源语料全文（GlossaryTerms 专用；普通元组=空=守卫不生效）。"""
    return str(getattr(glossary, "source_corpus", "") or "")


def _piece_blocked_as_variant(piece: str, source_corpus: str, occurrences: int) -> bool:
    """RXFIX-1 配对守卫：该串不得按错拼变体处理（两道守卫命中任一即禁）。

    ①优势形守卫：讲内出现 ≥GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES 次的
    串=本讲真实词形（37355 实证：电流 382 次/效应 104 次仍被整讲改写）；
    ②源语料守卫：串出现在课件 OCR/课程名语料=课程权威写法，绝不是变体。
    """
    if occurrences >= GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES:
        return True
    return bool(source_corpus) and piece in source_corpus


def _within_edit_distance(left: str, right: str, radius: int = _EDIT_RADIUS) -> bool:
    """同长=替换数；长度差 1=插入/删除。O(n) 双指针。"""
    if left == right:
        return False
    if abs(len(left) - len(right)) > radius:
        return False
    if len(left) == len(right):
        return sum(1 for a, b in zip(left, right) if a != b) <= radius
    short, long = (left, right) if len(left) < len(right) else (right, left)
    index = 0
    while index < len(short) and short[index] == long[index]:
        index += 1
    return short[index:] == long[index + 1:]


def _is_han(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _piece_always_embedded(piece: str, text: str) -> bool:
    """RXESCAPE-1 零证片段守卫的形态判据：piece 在 text 中的每次出现都前后
    紧邻汉字（无一处处于中文串边界=行首/行尾/标点/拉丁邻接）→ 该串只是更长
    真实词的内部片段（「电中性区」中的「电中」），不是词，绝不按错拼变体
    改写。存在任一边界出现 → 非伪影（正常词形），由既有守卫裁量。"""
    if not piece or not text:
        return False
    start = 0
    seen = False
    while True:
        index = text.find(piece, start)
        if index < 0:
            break
        seen = True
        left = text[index - 1] if index > 0 else ""
        right = text[index + len(piece)] if index + len(piece) < len(text) else ""
        if not (_is_han(left) and _is_han(right)):
            return False
        start = index + 1
    return seen


def _candidate_variants(segment_text: str, glossary: tuple[str, ...]):
    """产出一个中文串里的全部 (variant, term) 配对候选。

    串取「不限长中文连续段」——字幕句常常整句无标点，若按 2-8 字切段，
    跨越切点的错拼串就永远配不上词表词。
    """
    glossary_set = set(glossary)
    for run in re.findall(r"[\u4e00-\u9fa5]{2,}", segment_text):
        for size in range(_MAX_TERM_CHARS + 1, _MIN_TERM_CHARS - 1, -1):
            for start in range(0, len(run) - size + 1):
                piece = run[start:start + size]
                if piece in glossary_set:
                    continue
                for term in glossary:
                    if abs(len(term) - len(piece)) > _EDIT_RADIUS:
                        continue
                    if _MIN_TERM_CHARS <= len(piece) <= _MAX_TERM_CHARS + 1 and _within_edit_distance(piece, term):
                        yield piece, term


def resolve_course_terms(payload: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Resolve the course term closed set: payload ``glossary`` + env file.

    去重保序、去空、封顶 GLOSSARY_MAX_TERMS；两个来源都缺席返回空元组，
    调用方据此跳过术语层（零行为变化的缺省路径）。
    """
    values: list[str] = []
    raw = (payload or {}).get("glossary")
    if isinstance(raw, list):
        values.extend(str(item).strip() for item in raw)
    env_path = os.environ.get(TERM_GLOSSARY_ENV, "").strip()
    if env_path:
        try:
            lines = Path(env_path).read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        values.extend(line.strip() for line in lines)
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            deduped.append(value)
    return tuple(deduped[:GLOSSARY_MAX_TERMS])


# V4NONTHINK-1 件2：课程记忆示例 payload 桩（SUBTITLE-DEEP-1 包B 沉淀后接入的
# 读侧合同）。形状=与通用示例库同构的最小单元：{"input": [{"id","text"}...],
# "ops": [{"id","old","new"}...]}。conforming-only fail-closed：任一条目不成形
# 即整条丢弃（坏示例进不了提示词）；缺席=空元组=零行为变化。
def resolve_course_examples(payload: dict[str, Any] | None = None) -> tuple[dict[str, Any], ...]:
    raw = (payload or {}).get("examples")
    if not isinstance(raw, list):
        return ()
    resolved: list[dict[str, Any]] = []
    for item in raw[:GLOSSARY_MAX_TERMS]:
        if not isinstance(item, dict):
            continue
        raw_input = item.get("input")
        raw_ops = item.get("ops")
        if not isinstance(raw_input, list) or not raw_input or not isinstance(raw_ops, list):
            continue
        shaped_input: list[dict[str, str]] = []
        shaped_ops: list[dict[str, str]] = []
        valid = True
        for entry in raw_input:
            entry_id = str(entry.get("id") or "").strip() if isinstance(entry, dict) else ""
            entry_text = str(entry.get("text") or "").strip() if isinstance(entry, dict) else ""
            if not entry_id or not entry_text:
                valid = False
                break
            shaped_input.append({"id": entry_id, "text": entry_text})
        if valid:
            for op in raw_ops:
                op_id = str(op.get("id") or "").strip() if isinstance(op, dict) else ""
                op_old = str(op.get("old") or "") if isinstance(op, dict) else ""
                op_new = str(op.get("new") or "") if isinstance(op, dict) else ""
                if not op_id or not op_old or not op_new:
                    valid = False
                    break
                shaped_ops.append({"id": op_id, "old": op_old, "new": op_new})
        if valid:
            resolved.append({"input": shaped_input, "ops": shaped_ops})
    return tuple(resolved)


def resolve_asr_dict() -> tuple[tuple[str, str], ...]:
    """Resolve the ASR direct-replacement dictionary from the operator env file.

    逐行解析「错形1/错形2→正确」；去重保序后过闭环/对撞守卫——错形∈任何对
    的正确侧、或正确侧∈任何对的错形 → 相关对整对弃用（替换不得成链/互毁，
    双向混淆对如「A→B」与「B→A」自动双双出局）。文件缺席/不可读/无有效行
    → 空元组（调用方零行为变化）。
    """
    path = os.environ.get(ASR_DICT_ENV, "").strip()
    if not path:
        return ()
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()
    raw_pairs: list[tuple[str, str]] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.count(_ASR_DICT_SPLIT) != 1:
            continue  # 多靶（A→B/C 语境歧义）/畸形行 → 不入自动面
        wrong_side, target = (part.strip() for part in line.split(_ASR_DICT_SPLIT))
        if not wrong_side or not target or target.endswith("*"):
            continue  # 语境分派旗标（A3 分级）：禁入自动词典
        if "/" in target:
            continue  # 正确侧含 / = 多靶歧义（A→B/C 形）→ 不入自动面
        for wrong_form in wrong_side.split("/"):
            wrong_form = wrong_form.strip()
            if wrong_form:
                raw_pairs.append((wrong_form, target))
    deduped: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in raw_pairs:
        if pair not in seen:
            seen.add(pair)
            deduped.append(pair)
    if not deduped:
        return ()
    wrongs = {wrong for wrong, _ in deduped}
    targets = {target for _, target in deduped}
    return tuple(
        (wrong, target)
        for wrong, target in deduped
        if wrong not in targets
        and target not in wrongs
        and wrong not in target  # 自含守卫：错形⊂正确侧（阈值损→阈值损失形）
        # 的对禁入——替换后错形仍存在于正确侧内部（非幂等+复制伪影）。
    )


def _replace_dict_form(text: str, wrong: str, target: str) -> str:
    """单对替换：纯 ASCII 词形按整词边界+大小写不敏感；其余精确串替换。"""
    if _ASR_ASCII_FORM_RE.fullmatch(wrong):
        return re.sub(
            rf"\b{re.escape(wrong)}\b", target, text, flags=re.IGNORECASE
        )
    return text.replace(wrong, target)


# V010-SUBTITLE-BODY-1（2026-11-01，字幕本体清洗升级）：字幕面内建 ASR 修复闭集。
# 来源=A2-SUBREAD-1 fix-rules.md 120 词对全池实证分级（半器 7 讲+数集 8 讲共
# 15 讲 42,437 段逐形扫描，scratch-personal/subtitlebody1/pair_scan.json）+
# A4 在册族字幕面并入（体器族字幕零证不入=生成面 GENERATION_TERM_REPAIR_PAIRS
# 既有通道管辖；正存器/负存器/反相偏置族字幕有证并入）。分级纪律：
#   always  —— 错形为伪词形（汉语/课域无合法用法），无条件替换（仍受受保护形
#              变化回退硬门）；
#   context —— 错形为真词（度越/空缺/先结族），须本段出现任一语境词（``/``
#              分隔）才替换——语境词=讲域锚（浓度/载流子/时间常数/正偏…），
#              真词日常用法（速度越快/职位空缺/先结合了）不在同段同现=不触。
# 每条均过扫描上下文样本核验（人读定谳）；单字错形（套/掏/to/月）、多靶正形
# （β/β₀/β*、I_CBO/I_CEO）、真词高频双向形（逃避/积蓄/期间/室内/掌握/勺子
# /符合/电视/计算/创造）、含数字错形（TC1=数字删除守卫否决）一律候裁不入
# （宁漏勿错）。与 env 词典（resolve_asr_dict）合并后统一过闭环/对撞/自含
# 守卫：冲突=相关对整对弃用（fail-closed）。
SUBTITLE_ASR_REPAIR_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    # —— 集电结/集电极/集电区 族（伪词形，样本全证）——
    ("旗点节", "集电结", "always", ""),
    ("旗舰节", "集电结", "always", ""),
    ("节电节", "集电结", "always", ""),
    ("极电节", "集电结", "always", ""),
    ("基电结", "集电结", "always", ""),
    ("机电节", "集电结", "always", ""),
    ("骑辩解", "集电结", "always", ""),
    ("节点节", "集电结", "always", ""),
    ("基电极", "集电极", "always", ""),
    ("基电区", "集电区", "always", ""),
    # —— 发射结/发射极 族 ——
    ("发射节", "发射结", "always", ""),
    ("发射级", "发射极", "always", ""),
    # —— PN 结 族（先结=「先结合」真词碰撞 → context）——
    ("偏检", "PN结", "always", ""),
    ("篇接", "PN结", "always", ""),
    ("偏节", "PN结", "always", ""),
    ("偏结", "PN结", "always", ""),
    ("PNN结", "PN结", "always", ""),
    ("先结", "PN结", "context", "能带/反偏/正偏/掺杂/耗尽/开关"),
    ("片节", "PN结", "context", "掺金/开关/能带/反偏/正偏/耗尽"),
    # —— 器件/材料 族 ——
    ("金力管", "晶体管", "always", ""),
    ("精灵丸", "晶体管", "always", ""),
    ("双化镓", "砷化镓", "always", ""),
    ("载流者", "载流子", "always", ""),
    # —— 基区 族（机区=「停机区域」碰撞 → context）——
    ("机蓄", "基区", "always", ""),
    ("机区", "基区", "context", "掺杂/浓度/中性/发射/集电/电子/空穴"),
    # —— τ/λ/η/β 符号族（伪词形）——
    ("套币", "τB", "always", ""),
    ("掏币", "τB", "always", ""),
    ("涛逸", "τB", "always", ""),
    ("套地", "τD", "always", ""),
    ("掏地", "τD", "always", ""),
    ("涛娣", "τD", "always", ""),
    ("掏低", "τD", "always", ""),
    ("套皮", "τP", "always", ""),
    ("toppy", "τP", "always", ""),
    ("唾越", "渡越", "always", ""),
    ("镀月", "渡越", "always", ""),
    ("渡月", "渡越", "always", ""),
    ("作液", "渡越", "context", "时间/渡越/基区/发射结/集电结"),
    ("莱姆纳", "λ", "always", ""),
    ("两巴达", "两λ", "always", ""),
    ("伊塔", "η", "always", ""),
    ("叶塔", "η", "always", ""),
    ("N塔", "η", "always", ""),
    ("白搭倍", "β", "always", ""),
    ("百大倍", "β", "always", ""),
    ("别打倍", "β倍", "always", ""),
    # —— 势垒电容 族 ——
    ("式类兼容", "势垒电容", "always", ""),
    ("四类电容", "势垒电容", "always", ""),
    ("扩散兼容", "扩散电容", "always", ""),
    ("试点兼容", "势垒电容", "context", "扩散/PN/偏结/势垒"),
    # —— 费米能级 族 ——
    ("沸米", "费米", "always", ""),
    ("非分敏", "费米", "always", ""),
    ("非敏能级", "费米能级", "always", ""),
    ("非频等级", "费米能级", "always", ""),
    # —— 物理量/效应 族 ——
    ("数据系数", "输运系数", "always", ""),
    ("电位密度", "电流密度", "always", ""),
    ("问阶", "未知", "always", ""),
    ("复号", "符号", "always", ""),
    ("时间长作", "时间常数", "always", ""),
    ("时间长数", "时间常数", "always", ""),
    ("平响", "频响", "always", ""),  # 超串守卫见 _SUBTITLE_PAIR_SUPERSTRING_GUARDS（电平响/水平响）
    ("高频优质", "高频优值", "always", ""),
    ("分大系数", "放大系数", "always", ""),
    ("共积极", "共基极", "always", ""),
    # （g极→基极 已弃用：CONTENT-FIX-1 A1——g极=栅极合法缩写（真词禁入违规），
    #  live sub680954 seg1181 仅因大小写幸免误伤；见 GLOSSARY_A1_CHANGELOG）
    ("正重态", "重掺", "always", ""),
    ("键变态", "界面态", "always", ""),
    ("自震荡", "自激振荡", "always", ""),
    ("欧利效应", "厄利效应", "always", ""),
    ("恶意效应", "厄利效应", "always", ""),
    ("水崩", "雪崩", "always", ""),
    ("科克效应", "柯克效应", "always", ""),
    ("苛刻效应", "柯克效应", "always", ""),
    ("穿透点用", "穿透电流", "always", ""),
    ("扩展长度", "扩散长度", "always", ""),
    ("扩大系数", "扩散系数", "always", ""),
    ("超向因子", "超相移因子", "always", ""),
    # （电位控制→电荷控制 原 always 级降 context（V010-CONTENT-FIX-2 R2）：
    #  电位控制=合法搭配（如「栅极电位控制」），真词错形按分级纪律须语境门）
    ("电位控制", "电荷控制", "context", "电荷/注入/开关"),
    # —— N⁺ 与锁存器（A4 在册族字幕面并入）——
    # （n正 小写形补配（V010-CONTENT-FIX-2 R1②）：live 9 段中 6 段小写
    #  n正 全漏纠（sub665055 seg1053「n正p型」等），大小写口径缺口）
    ("N正", "N⁺", "context", "区/掺杂/浓度/电子/结"),
    ("n正", "n⁺", "context", "区/掺杂/浓度/电子/结"),
    # （重餐→重掺 新增对（V010-CONTENT-FIX-2 R1③）：sub697542 seg1732
    #  「重餐的机区」=重掺的基区，未配对 ASR 错形）
    ("正存器", "正锁存器", "always", ""),
    ("负存器", "负锁存器", "always", ""),
    ("重餐", "重掺", "always", ""),
    # —— 反相→反向 搭配级修复（A4 always 族；字幕污染实证 659504×3）——
    ("反相饱和电流", "反向饱和电流", "always", ""),
    ("反相饱和", "反向饱和", "always", ""),
    ("反相偏置", "反向偏置", "always", ""),
    ("反相关断", "反向关断", "always", ""),
    # —— 真词错形（context 门：讲域锚同段才替换）——
    # （度越/平响 超串守卫见 _SUBTITLE_PAIR_SUPERSTRING_GUARDS；
    #  基片→基区 收窄为「基片电阻」搭配级（V010-CONTENT-FIX-2 R2）：
    #  基片=substrate 半导体真实术语，与基区语义冲突，宽形潜伏误伤）
    ("度越", "渡越", "context", "时间/常数/频率"),
    ("空缺", "空穴", "context", "浓度/载流子/电子/空穴/复合/电场/掺杂/少数/少子/电流/准能级"),
    ("共涉及", "共射极", "context", "基极/发射极/电路/放大/输入/输出/共射/截止频率"),
    ("发射机", "发射极", "context", "注入/少子/基区/正偏/反偏/电子"),
    ("基片电阻", "基区电阻", "context", "RBB"),
    ("超亮", "超量", "context", "正偏/饱和/电荷/存储"),
    # —— chengdian 族（V010-NIGHT-SUBTITLE-1 字幕层真空档补档，2026-11-14）——
    # 来源=REROLL-BATCH-2 Wave4 白名单存疑档三语境族（一般成电=成立/亚阈值
    # 成电=漏电/交台成电=台积电；summary 侧 88 行封闭表 ca69e09f 同源错形）。
    # 现役库字幕零实例（664816 两处=建模成/接成 合法句）→ 本组=未来 ASR
    # 复发的防复发钉，重掷后自愈通道。只收前缀锚伪词形；裸形 成电/成电平/
    # 成电容/不成电 多靶+「X成+电*」合法边界碰撞（形成电容/等效成电阻/
    # 达成电平）一律不入自动面（宁漏勿错，与多靶禁入同律）。长串先行：
    # 亚阈值成电路 先于 亚阈值成电。
    ("亚阈值成电路", "亚阈值漏电流", "always", ""),
    # —— chengdian-2 族（V010-SEMESTER-CLOSEOUT-1 708541 返工补档，2026-11-23）——
    # 来源=SEMESTER-CLOSEOUT 道 RED 证据（收据 import-r2f-708541-20261122-221949
    # +live ts 面 chengdian_unknown×8+读面 逻成电路×3/数字集路×2）。定性=该讲
    # 生成侧 LLM 输出错形注入（转写三面 segments/srt/vtt 逐面实核=零伪形，红面
    # 纯在摘要 md），真词读法逐处核实：锁存器成电平=受电平（字幕 s130-134
    # 「锁容器…是受这个使用电瓶影响」受字锚）；流程更成电/工具成电度=成熟/
    # 成熟度（字幕 s454「更成熟」在位+R3 复判）；错误成电=放电（动态逻辑串联
    # 误放电，CONTENTFIX-2 671178「RC成电到50%」→放电 先例）；亚阈值成电
    # (成电)=漏电(放电)（692150/681269 先例+R3 复判）；主要成电来自=漏电来自
    # （带「来自」尾锚防「主要成电容」合法超串）；逻成电路=逻辑电路（字幕
    # s108「组合逻辑电路」正形在位）；数字集路=数字集成电路（成电脱落形，
    # 字幕正形 9 处在位）。全部 5-7 字伪词形锚、零合法读法→always 级；裸形
    # 仍禁入（宁漏勿错不变）。长串先行：亚阈值成电成电 先于 亚阈值成电。
    ("亚阈值成电成电", "亚阈值漏电放电", "always", ""),
    ("亚阈值成电", "亚阈值漏电", "always", ""),
    ("交台成电", "交给台积电", "always", ""),
    ("一般成电", "一般成立", "context", "前提/假设/近似/推导/条件/情况/通常"),
    ("锁存器成电平", "锁存器受电平", "always", ""),
    ("流程更成电", "流程更成熟", "always", ""),
    ("工具成电度", "工具成熟度", "always", ""),
    ("数字集路", "数字集成电路", "always", ""),
    ("错误成电", "错误放电", "always", ""),
    ("主要成电来自", "主要漏电来自", "always", ""),
    ("逻成电路", "逻辑电路", "always", ""),
    # —— 纳川反哺批·A（NACHUAN-CONSUME-1，2026-11-23；伪词形 always 面）——
    # 来源=纳川全区深读五份反哺文件（Nachuan/docs/study/cl-feedback-
    # {digitalic,nc}-20261112/{device,analog,memory}-20261113，人工核实级
    # 错误语料全集，逐条带段锚）。分级与既有纪律同源：错形为伪词形（本课
    # 域无合法用法）=always；真词错形=context（讲域锚同段才替换）。多靶/
    # 边界碰撞/与既有词典同形不同映射者（机蓄/扩展长度/反相裸形/三极/
    # 单字与真词高频族等）一律登记不入（宁漏勿错），排除清单与逐对证据
    # 见 archive/external-artifacts/top-model-results-20260930/
    # product-nachuanconsume-result-20261123.md。长串先行：u sB c 先于 u sB。
    # —— 数集/NC 逻辑域（宇飞门族跨课双证=数集⑤⑥⑧+NC⑤⑦）——
    # （宇飞门/语飞文→与非门、货飞门→或非门：目标含「非」=受保护否定词，
    #  字幕面 _protected_change 整段无 alternate 硬门拒改——全课最高频错族
    #  在字幕面天然不可修，仅生成面 GENERATION_TERM_REPAIR_PAIRS 可落地；
    #  字幕面守卫演进（闭集目标白名单/alternate 支路）候总控，登记见结果
    #  文件 §守卫边界。目标侧引入 ASCII 数字/连字符的对同理字幕面不入。）
    ("双网台旗键", "双稳态", "always", ""),
    ("白它指", "β值", "always", ""),
    ("永元区", "有源区", "always", ""),
    ("双锁效应", "闩锁效应", "always", ""),
    ("寄算", "计算", "always", ""),
    ("ASQ", "LSQ", "always", ""),
    ("配备s点", "Dennard scaling", "always", ""),
    ("risgo往fiscook变", "从 RISC 往 CISC 变", "always", ""),
    ("cyclar", "cycle", "always", ""),
    ("depedar", "decoder", "always", ""),
    ("pipe兰", "pipeline", "always", ""),
    ("l 牧", "李沐", "always", ""),
    ("s lam", "SRAM", "always", ""),
    ("lars filar", "register file", "always", ""),
    ("新one delta", "ΔΣ", "always", ""),
    ("free equation", "Friis equation", "always", ""),
    ("kiatness", "Cadence", "always", ""),
    ("IRegulator", "regulator", "always", ""),
    ("IRegulation", "regulation", "always", ""),
    ("IRandom", "random", "always", ""),
    ("新校园", "信号源", "always", ""),
    ("胎帽的机制", "timeout 机制", "always", ""),
    ("函数发射器", "函数发生器", "always", ""),
    ("阳历的损失", "良率的损失", "always", ""),
    ("皮肤一测", "频谱仪测", "always", ""),
    ("u sB", "USB", "always", ""),
    ("s p a", "SPI", "always", ""),
    ("G p iB", "GPIB", "always", ""),
    ("MOSt Spite", "MOSFET", "always", ""),
    ("MOSplale", "MOSFET", "always", ""),
    ("MOSP配ad", "MOSFET", "always", ""),
    ("莫斯派", "MOSFET", "always", ""),
    ("N比ouse", "NMOS", "always", ""),
    ("P比ouse", "PMOS", "always", ""),
    ("B G T", "BJT", "always", ""),
    ("斜波", "谐波", "always", ""),
    ("斜坡失真", "谐波失真", "always", ""),
    ("天向争议", "天线增益", "always", ""),
    ("学习亏损", "路径损耗", "always", ""),
    # —— 器件域（BJT/PN 结/高频）——
    ("发射集", "发射极", "always", ""),
    ("PNN G", "PN结", "always", ""),
    ("杯结", "PN结", "always", ""),
    ("带尽区", "耗尽区", "always", ""),
    ("ICBU", "ICBO", "always", ""),
    ("IC B o", "ICBO", "always", ""),
    ("ic b u", "ICBO", "always", ""),
    ("IEBU", "IEBO", "always", ""),
    ("克苛下应", "柯克效应", "always", ""),
    ("苛刻相信", "柯克效应", "always", ""),
    ("可效应", "柯克效应", "always", ""),
    ("workbs效应", "韦伯斯特效应", "always", ""),
    ("工作bs", "韦伯斯特效应", "always", ""),
    ("欧利", "厄利", "always", ""),
    ("沃利电压", "厄利电压", "always", ""),
    ("已里电压", "厄利电压", "always", ""),
    ("基变效应", "集边效应", "always", ""),
    ("超象因子", "超相移因子", "always", ""),
    ("抛向因子", "超相移因子", "always", ""),
    ("超强影子", "超相移因子", "always", ""),
    ("朝向影子", "超相移因子", "always", ""),
    ("莱姆达", "λ", "always", ""),
    ("lemda", "λ", "always", ""),
    ("发捷电容", "扩散电容", "always", ""),
    ("川大电流", "位移电流", "always", ""),
    ("E指数的酸碱方程", "E指数的扩散方程", "always", ""),
    ("拍型", "π型", "always", ""),
    ("拍形", "π型", "always", ""),
    ("生化钾", "砷化镓", "always", ""),
    ("铁链管", "铁电材料", "always", ""),
    ("铁链材料", "铁电材料", "always", ""),
    ("旗宽", "鳍宽", "always", ""),
    ("压抑值", "亚阈值", "always", ""),
    ("三氧层", "栅氧层", "always", ""),
    ("三电压", "栅电压", "always", ""),
    ("三压", "栅压", "always", ""),
    ("物理园区", "布里渊区", "always", ""),
    # （不二字曼→玻尔兹曼：错形含受保护否定词「不」，移除即拒改——字幕面
    #  不可修，生成面收（见 GENERATION 面）；同律未安→微安错形含「未」且
    #  md 面有「未安装」误伤风险，两面均不入，登记候总控。）
    # —— 测量域（模电测试；×1/×10 探头两对移入下方 context 面）——
    # —— 存储域（sense amplifier/GIDL/1T1C/人名伪形族）——
    ("快捷密码器", "灵敏放大器", "always", ""),
    ("电视密码器", "地址译码器", "always", ""),
    ("session prior", "sense amplifier", "always", ""),
    ("sense of file", "sense amplifier", "always", ""),
    ("d ram", "DRAM", "always", ""),
    ("TIDL", "GIDL", "always", ""),
    ("GRPL", "GIDL", "always", ""),
    ("Traidl", "GIDL", "always", ""),
    ("g二dl", "GIDL", "always", ""),
    ("GRDO", "GIDL", "always", ""),
    # （eTEC/E P E C/aT E C/e T e c→1T1C 与 C 幅零三/c 幺零三/c 三幺零→
    #  Intel 1103/3101、嗨k→high-k 同属目标侧带数字/连字符：字幕面被
    #  受保护形硬门拦截不入，生成面收，登记见块首注与结果文件）
    ("一论里上", "eLearning 上", "always", ""),
    ("multified", "MOSFET", "always", ""),
    ("hige 帮定", "hybrid bonding", "always", ""),
    ("分母定律", "欧姆定律", "always", ""),
    ("造成容限", "噪声容限", "always", ""),
    ("冒失管", "MOS管", "always", ""),
    ("读取经济管", "读取晶体管", "always", ""),
    ("串通漏电", "穿通漏电", "always", ""),
    ("光态电流", "关态电流", "always", ""),
    ("高槽电容", "沟槽电容", "always", ""),
    ("柴机电", "台积电", "always", ""),
    ("那勒纳德", "Dennard", "always", ""),
    ("阿必达", "尔必达", "always", ""),
    ("赫尔瑞斯特", "Hollerith", "always", ""),
    ("柔哈锰", "Rowhammer", "always", ""),
    ("航垂效应", "行锤效应", "always", ""),
    ("polysilecon", "polysilicon", "always", ""),
    ("ITCO", "IGZO", "always", ""),
    ("浮栅金经馆", "浮栅晶体管", "always", ""),
    ("浮栅经济网", "浮栅晶体管", "always", ""),
    ("税端的电流密度", "隧穿的电流密度", "always", ""),
    ("原级复电", "源极附近", "always", ""),
    # —— 纳川反哺批·B（真词错形 context 面：讲域锚同段才替换，真词日常
    # 用法不触——与 机区/先结/空缺 既有族同律。锚全部避开目标词自身，
    # 防错形自含锚造成的门失效）——
    # —— 数集/NC 逻辑域 ——
    ("反应器", "反相器", "context", "CMOS/PMOS/NMOS/逻辑/静态/动态/级联/输入/输出/延迟/门电路/串联/锁存/环路/增益/阈值/驱动"),
    ("反射器", "反相器", "context", "CMOS/PMOS/NMOS/逻辑/静态/动态/级联/输入/输出/延迟/门电路/串联/锁存/环路/增益/阈值/驱动"),
    ("发芽期", "反相器", "context", "CMOS/PMOS/NMOS/逻辑/静态/动态/级联/输入/输出/延迟/门电路/串联/锁存/环路/增益/阈值/驱动"),
    ("有园区", "有源区", "context", "MOS/晶体管/栅/漏/衬底/掺杂/饱和/扩散/击穿"),
    ("国际努力", "逻辑努力", "context", "逻辑/扇出/延迟/栅/级联/门/链路"),
    ("等效删除", "等效扇出", "context", "门/逻辑/负载/延迟/驱动/输入"),
    ("有效删除", "有效扇出", "context", "门/逻辑/负载/延迟/驱动/输入"),
    ("双轮胎", "双稳态", "context", "锁存器/触发器/电路/存储/时钟/翻转"),
    ("搜索效应", "闩锁效应", "context", "CMOS/衬底/寄生/电源/可控硅/PN/闩锁"),
    ("刊物表", "勘误表", "context", "教材/更正/错误/附录/印刷"),
    ("抵扣", "decode", "context", "指令/译码/流水线/RISC/CISC/地址/访存/多核/周期"),
    # —— 器件域 ——
    ("PN节", "PN结", "context", "正偏/反偏/掺杂/耗尽/能带/二极管/空间电荷/内建"),
    ("冰结", "PN结", "context", "正偏/反偏/掺杂/耗尽/能带/二极管/内建"),
    ("雷电区", "耗尽区", "context", "耗尽/PN/结/宽度/掺杂/空间电荷/电容"),
    ("课程效应", "柯克效应", "context", "基区/注入/集电/BJT/展宽/电流/放大/发射"),
    ("韦伯效应", "韦伯斯特效应", "context", "基区/输运/扩散/电场/高频/注入/BJT"),
    ("超前因子", "超相移因子", "context", "相位/波特/极点/频率/复极"),
    ("一塔", "η", "context", "电场/因子/修正/系数/超相/沟长"),
    ("硬程", "η", "context", "电场/因子/修正/系数/超相"),
    ("石安", "微安", "context", "电流/毫安/安培/表笔/挡位/万用表/测量"),
    ("正片", "正偏", "context", "反偏/二极管/导通/死区/电压/PN/结"),
    ("正品", "正偏", "context", "反偏/二极管/导通/死区/电压/PN/结"),
    ("半截", "反偏", "context", "正偏/二极管/电压/导通/截止/PN/结"),
    ("分泌能力", "费米能级", "context", "能级/电子/半导体/掺杂/热平衡"),
    ("签约率", "迁移率", "context", "载流子/电子/空穴/漂移/散射/半导体"),
    ("爱因斯坦分布", "爱因斯坦关系", "context", "扩散/迁移率/载流子/半导体/热平衡/掺杂"),
    ("开账号", "开根号", "context", "平方/根号/公式/计算/数值/乘"),
    ("梯形", "T型", "context", "等效/电路/模型/混合/π/参数"),
    ("量缸", "量纲", "context", "单位/物理/方程/分析/推导"),
    ("亮刚", "量纲", "context", "单位/物理/方程/分析/推导"),
    ("徐数", "虚数", "context", "扩散/方程/电磁/波动/函数/阻抗"),
    ("业务方面", "Ebers-Moll 方程", "context", "方程/模型/晶体管/发射/基极/电流"),
    ("能量手环", "能量守恒", "context", "功耗/能耗/计算/存储/瓦"),
    # （十一节气→时域截取/诚意→×1/诚实→×10/业务方面→Ebers-Moll 方程 等
    #  受保护形交互对：错形侧含中文数字串（十一）或目标侧带数字/连字符
    #  （×1/×10/Ebers-Moll）→ 字幕面被 _protected_change 拦截不入；生成面
    #  收（无此守卫），登记见块首注与结果文件 §守卫边界）
    # —— 测量域（模电测试）——
    ("评估仪", "频谱仪", "context", "频谱/信号/测量/扫频/仪器/波形"),
    ("争议", "增益", "context", "放大/天线/环路/链路/接收/分贝/输入/输出"),
    ("预报", "运放", "context", "放大/失调/偏置/运算/输入/输出/741"),
    ("衣服", "一伏", "context", "电压/万用表/表笔/读数/挡位/位线/伏"),
    ("卡片", "好片", "context", "晶圆/良率/工艺/损失/合格"),
    ("高速", "高阻", "context", "阻抗/探头/输入/欧姆/示波器/兆欧/挡"),
    ("视频", "射频", "context", "天线/通信/无线/毫米波/调制/同轴/RF"),
    ("规划", "归一化", "context", "采样/频谱/DFT/FFT/变换/离散/频率"),
    ("内存", "内阻", "context", "万用表/表笔/欧姆/负载/输出阻抗"),
    ("实际系统", "时基系统", "context", "示波器/扫描/触发/时基/水平/屏幕"),
    ("时间系统", "时基系统", "context", "示波器/扫描/触发/时基/水平/屏幕"),
    ("针头", "帧头", "context", "触发/帧/数据/串口/协议/码流"),
    ("条幅", "调幅", "context", "调制/载波/幅度/信号/正弦/包络"),
    ("忽略变换", "傅里叶变换", "context", "级数/频谱/系数/正弦/频率/三角/FFT"),
    ("调试", "调制", "context", "载波/解调/调幅/调频/正弦/AM/FM"),
    ("肿瘤", "整流", "context", "二极管/桥/滤波/电源/稳压/波/电路"),
    ("全时延", "群时延", "context", "相位/传输线/网络/频率/色散/正弦/失真"),
    ("复类", "傅里叶", "context", "变换/级数/频谱/正弦/频率/FFT/系数"),
    ("复裂", "傅里叶", "context", "变换/级数/频谱/正弦/频率/FFT/系数"),
    ("复略", "傅里叶", "context", "变换/级数/频谱/正弦/频率/FFT/系数"),
    ("负列", "傅里叶", "context", "变换/级数/频谱/正弦/频率/FFT/系数"),
    # —— 存储域 ——
    ("sensor file", "sense amplifier", "context", "DRAM/位线/行/存储/读出/单元/刷新/电容"),
    # （E T C/e t E C→1T1C、三D ram→3D DRAM、high配→high-k：目标侧带
    #  数字/连字符，字幕面被受保护形硬门拦截不入；生成面收，登记同上）
    ("密码器", "译码器", "context", "地址/行/列/选通/字线/位线/输入"),
    ("主变的存储器", "阻变存储器", "context", "RRAM/电阻/非易失/新型/忆阻"),
    ("客户作业", "课后作业", "context", "同学/提交/截止/布置"),
    ("战略的效率", "阵列的效率", "context", "NAND/闪存/存储/读出/位线/百分比"),
    ("玉曲", "预取", "context", "DRAM/访存/行/列/突发/数据"),
    ("读取力度", "读取裕度", "context", "DRAM/位线/电压/单元/刷新/电容/读出"),
    ("漏气漏电", "漏极漏电", "context", "晶体管/单元/穿通/结/反偏/DRAM/亚阈"),
    ("进气管", "晶体管", "context", "DRAM/电流/栅/单元/存储/位线/源/漏"),
    ("白图", "版图", "context", "layout/掩模/工艺/设计/布线"),
    ("养鱼漏电", "亚阈值漏电", "context", "SRAM/单元/保持/伏特/晶体管/栅"),
    ("养殖区", "亚阈值区", "context", "SRAM/电流/伏特/漏电/晶体管/单元/栅"),
    ("招生", "噪声", "context", "容限/涨落/波动/干扰"),
    ("马鞍型", "鞍形栅", "context", "DRAM/栅/结构/单元/电容/比特/存储"),
    ("甲方断开", "下方断开", "context", "NAND/串/单元/选中/晶体管/位线/沟道/导通"),
    ("旋风晶体管", "选通晶体管", "context", "NAND/串/选中/单元/存储/栅/字线"),
    ("构造热电", "沟道热电子", "context", "注入/氧化层/电子/衬底/隧穿/热/栅"),
    ("信源电", "幸运电子", "context", "注入/电子/栅/氧化层/隧穿/擦写/擦除"),
    ("信用链", "幸运电子", "context", "注入/电子/栅/氧化层/隧穿/擦写/擦除"),
    ("气垫损伤", "器件损伤", "context", "可靠性/隧穿/氧化层/栅/注入/擦写/保持"),
    ("佛山的电压", "浮栅的电压", "context", "Flash/电荷/擦除/隧穿/存储/闪存/栅"),
    ("佛山城东区", "浮栅存储层", "context", "电荷/擦除/存储/隧穿/闪存/栅/Flash"),
    ("釜山里头", "浮栅里头", "context", "电荷/电子/存储/擦除/隧穿/闪存/栅"),
    ("釜山城", "浮栅层", "context", "电荷/电子/存储/擦除/隧穿/闪存/栅"),
    ("辐照器件", "浮栅器件", "context", "Flash/擦除/电荷/存储/隧穿/闪存/编程"),
    ("辐照晶体管", "浮栅晶体管", "context", "Flash/擦除/电荷/存储/隧穿/闪存/编程"),
    ("唐纳德", "Dennard", "context", "缩放/DRAM/工艺/存储/晶体管/MOS/内存"),
    ("巴林", "巴丁", "context", "晶体管/肖克利/发明/诺贝尔/贝尔/点接触"),
    # —— 纳川 R9 批·A（DICT-MERGE-1，2026-11-24；批次 2+3 全文深读勘误账）——
    # 来源=五课 26,004 段全文深读底稿增补节（OpREAD-{DIG,DEV,NC,MEM,ANA} 各
    # 课 lecture-XX.md 增补节+lane 结果文件，逐条带段号锚）+FB-VERIFY-01 抽验
    # 双证 8 组（持续失踪/多金针刀/唱片/监旅馆/长江基金管/佛山/主变/预值）。
    # 本块=伪词形 always 面（3+ 字伪短语或无合法读法的 ASCII 乱形，全局安全）；
    # 真词/两字组合形/单课系统性族一律走下方 COURSE_SUBTITLE_REPAIR_PAIRS
    # 课程级谓词面（R9 新机制：词对挂课程限定，跨课零触）。排除登记（多靶/
    # 存疑/数字/人名/无法复核）见 product-dictmerge-result-20261124.md。
    # —— 数集/NC 逻辑域 ——
    ("石中溃通", "时钟馈通", "always", ""),
    ("时终亏通", "时钟馈通", "always", ""),
    ("时钟窥龙", "时钟馈通", "always", ""),
    ("时钟汇通", "时钟馈通", "always", ""),
    ("多金针刀植用于局部溃疡", "多晶硅只适用于局部互连", "always", ""),
    ("i war", "Elmore", "always", ""),
    ("叉八分", "插 buffer", "always", ""),
    # —— 器件域 ——
    ("监旅馆", "场效应晶体管", "always", ""),
    ("晶灵馆", "场效应晶体管", "always", ""),
    ("精灵馆", "场效应晶体管", "always", ""),
    ("晶灵管", "晶体管", "always", ""),
    ("现金率管", "晶体管", "always", ""),
    ("经力管", "晶体管", "always", ""),
    ("进灵管", "晶体管", "always", ""),
    ("经纬管", "晶体管", "always", ""),
    ("准分频电级", "准费米能级", "always", ""),
    ("分辨能级", "费米能级", "always", ""),
    ("分秘能级", "费米能级", "always", ""),
    ("反片节", "反偏结", "always", ""),
    ("能耐图", "能带图", "always", ""),
    # （长江基金管→场效应晶体管：FB-VERIFY 双证但错形含真专名前缀「长江基金」
    #  （长江基金管理=真实机构名，后随「理」类超串碰撞），降级为器件课程级
    #  always（COURSE 面），宁漏勿错。）
    # —— NC 域（GPU 史/向量架构）——
    ("浅馈潜困", "前馈旁路", "always", ""),
    ("拉姆德尔", "阿姆达尔", "always", ""),
    ("buctor", "vector", "always", ""),
    ("veter", "vector", "always", ""),  # veteran 由 \b 边界守卫
    ("vetor", "vector", "always", ""),
    ("galla", "scalar", "always", ""),  # gallant 由 \b 边界守卫
    ("typlan", "pipeline", "always", ""),
    ("喜坤秀", "serial", "always", ""),
    ("库大", "CUDA", "always", ""),  # 数据库大/词库大/题库大/仓库大 超串守卫见守卫表
    ("固大", "CUDA", "always", ""),
    ("酷大", "CUDA", "always", ""),
    ("酷打", "CUDA", "always", ""),
    ("哭裆", "CUDA", "always", ""),
    ("gooda", "CUDA", "always", ""),
    ("my x sport", "MindSpore", "always", ""),
    ("teccer code", "Tensor Core", "always", ""),
    ("t e s l o l", "Tensor Core", "always", ""),
    ("sythoor ic array", "systolic array", "always", ""),
    ("systeoric car eer", "systolic array", "always", ""),
    ("motist reading", "multithreading", "always", ""),
    ("mottirddi ng", "multithreading", "always", ""),
    ("philicon graphs", "Silicon Graphics", "always", ""),
    ("james es cluck", "James Clark", "always", ""),
    ("pasass ca", "Pascal", "always", ""),
    ("x i x net", "AlexNet", "always", ""),
    ("发费率", "稀疏率", "always", ""),
    ("specicity", "sparsity", "always", ""),
    ("mar log", "Verilog", "always", ""),
    ("parlioo", "Palo Alto", "always", ""),
    # —— 测量域（模电：网分/频谱仪/汉宁窗族）——
    ("power vider", "power divider", "always", ""),
    ("power comber", "power combiner", "always", ""),
    ("rootion baluies", "resolution bandwidth", "always", ""),
    ("手动序源", "史密斯圆图", "always", ""),
    ("史密室员", "史密斯圆图", "always", ""),
    ("等阻源", "等电阻圆", "always", ""),
    ("高速接合测", "高速接口测试", "always", ""),
    ("by ad 耳猪", "bidirectional", "always", ""),
    ("s v s w", "VSWR", "always", ""),
    ("代词纪念", "DUT", "always", ""),
    ("代词基件", "DUT", "always", ""),
    ("分仪面", "频谱仪", "always", ""),
    ("判凝霜", "汉宁窗", "always", ""),
    ("碳林窗", "汉宁窗", "always", ""),
    ("翰林窗", "汉宁窗", "always", ""),
    # —— 嘉宾课域（模电·生物医疗芯片测试；伪词形英文乱码族）——
    ("moduvate", "modulate", "always", ""),
    ("silicon photo multipyer", "SiPM", "always", ""),
    ("equlibium", "equilibrium", "always", ""),
    ("k s et", "Keysight", "always", ""),
    # —— 存储域（r sic k=ISSCC 三星 2014 704638 段2541 锚）——
    ("r sic k", "ISSCC", "always", ""),
)


# V010-CONTENT-FIX-1（A1）：超串守卫表——错形为某合法词真子串时，仅当其前驱
# 字符不在守卫集才替换（如 偏结⊂反偏结/正偏结：live sub697542/756364 误伤 ×5
# 段实证）。未列出的对不受影响；守卫只放宽（少替换），不改宽任何替换。
# V010-CONTENT-FIX-2（R2）扩两项：度越（比较级前驱 速度越/幅度越 类误伤
# sub682302 seg706 实证「速度越快→速渡越」）；平响（电平响应/水平响应 超串）。
_SUBTITLE_PAIR_SUPERSTRING_GUARDS: dict[str, tuple[str, ...]] = {
    "偏结": ("反", "正"),
    "度越": ("强", "幅", "梯", "角", "速", "温", "浓", "精"),
    "平响": ("电", "水"),
    # R9 批：库大→CUDA（数据库大/词库大/题库大/仓库大 合法超串前驱黑名单）；
    # 同部→同步（不同部分/同部门/相同部分/共同部分 合法超串前驱黑名单）；
    # 十步→实部（模电课程级 context 对，五十步/几十步 数量短语前驱黑名单）。
    "库大": ("据", "词", "题", "仓"),
    "同部": ("不", "门", "相", "共"),
    "十步": ("一", "二", "三", "四", "五", "六", "七", "八", "九", "百", "千", "几"),
}

# DICT-MERGE-1（2026-11-24，R9 课程级谓词面）：纳川批次 2+3 全文深读勘误账
# 中「真词错形/两字组合形/单课系统性族」的落地面。先例=上方 context 门形态
# （讲域锚同段才替换），本面在其上加课程限定：词对只在命中的课程内生效，
# 跨课零触（宁漏勿错——真词在课域外的合法用法永不改写，如 佛山=城市/
# 电影=影片/扩大=CUDA 语境外的本义）。两级 tier 语义与字幕面同源：
#   always  —— 课域内伪词形（在该课程语境无合法读法，但跨课不能保证，如
#              干码/恰集/税穿），课程内无条件替换（仍受受保护形/超串守卫）；
#   context —— 真词/两字组合形（勺子/电影/扩大/唱片），课程内+讲域锚同段
#              才替换，双门（课程门+语境门）。
# 课程键由课程标题子串解析（resolve_course_key）；未命中/空标题 → 空 key →
# 本面整体不生效（fail-closed，零行为变化）。与全局面同受闭环/对撞/自含
# 守卫（_resolve_subtitle_repair_pairs 合并全集校验，冲突=fail-closed）。
# 生成面同源通道=COURSE_GENERATION_REPAIR_PAIRS（always 级镜像，见下）。
COURSE_SUBTITLE_REPAIR_PAIRS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    # —— digital-ic（数字集成电路；750055/703714/708541 三讲全读语料）——
    "digital-ic": (
        ("持续失踪", "时序与时钟", "always", ""),
        ("时序火", "时序弧", "always", ""),
        ("time me up", "时序弧", "always", ""),
        ("三级自对准", "栅级自对准", "always", ""),
        ("突通", "同步", "always", ""),
        ("u 零", "异步", "always", ""),
        ("异谷", "异步", "always", ""),
        ("延石", "延时", "always", ""),
        ("原喽", "有源区", "always", ""),
        ("持序", "时序", "context", "时钟/建立/触发/路径/检查/分析"),
        ("时续", "时序", "context", "时钟/建立/触发/路径/检查/分析"),
        ("实续", "时序", "context", "时钟/建立/触发/路径/检查/分析"),
        ("食续", "时序", "context", "时钟/建立/触发/路径/检查/分析"),
        ("通讯", "同步", "context", "时钟/异步/触发/电路/复位"),
        ("同部", "同步", "context", "时钟/异步/触发/电路/复位"),
        ("义务", "异步", "context", "时钟/同步/触发/电路/复位"),
        ("岩石", "延时", "context", "延迟/传播/路径/负载/门"),
        ("验试", "延时", "context", "延迟/传播/路径/负载/门"),
        ("原石", "延时", "context", "延迟/传播/路径/负载/门"),
        ("安井", "N阱", "context", "阱/掺杂/衬底/反偏/工艺"),
        ("安静", "N阱", "context", "阱/掺杂/衬底/反偏/工艺"),
        ("安景", "N阱", "context", "阱/掺杂/衬底/反偏/工艺"),
        ("有人去", "有源区", "context", "MOS/晶体管/栅/漏/衬底/掺杂/饱和/扩散/击穿"),
        ("接收口", "contact", "context", "通孔/金属/版图/接触/层"),
        ("接入口", "contact", "context", "通孔/金属/版图/接触/层"),
        ("康泰", "contact", "context", "通孔/金属/版图/接触/层"),
        ("经济管", "晶体管", "context", "MOS/栅/CMOS/多晶硅/有源/双极"),
        ("c mouse", "CMOS", "context", "电路/反相器/逻辑/栅/工艺"),
        ("sea mouse", "CMOS", "context", "电路/反相器/逻辑/栅/工艺"),
        ("steam os", "CMOS", "context", "电路/反相器/逻辑/栅/工艺"),
        ("经济保", "晶体管", "context", "版图/多晶硅/栅/CMOS/工艺/有源"),
        ("腐蚀土", "俯视图", "context", "版图/布局/结构/画"),
        ("反转胶", "反转型胶", "context", "光刻/显影/曝光/涂胶"),
        ("插 offer", "插 buffer", "context", "缓冲/驱动/单元/链/负载"),
    ),
    # —— device-physics（半导体器件原理；702305/708281 两讲全读语料）——
    "device-physics": (
        ("预值", "阈值", "always", ""),
        ("预室", "阈值", "always", ""),
        ("追张", "隧穿", "always", ""),
        ("肺敏", "费米", "always", ""),
        ("炸带", "价带", "always", ""),
        ("架带", "价带", "always", ""),
        ("勾道", "沟道", "always", ""),
        ("缸道", "沟道", "always", ""),
        ("烧子", "少子", "always", ""),
        ("切约率", "迁移率", "always", ""),
        ("蹭片", "衬偏", "always", ""),
        ("秤平", "衬偏", "always", ""),
        ("长江基金管", "场效应晶体管", "always", ""),
        ("预制", "阈值", "context", "电压/开启/亚阈/衬偏/漏/栅"),
        ("视力", "势垒", "context", "耗尽/PN/内建/电容/结/隧穿"),
        ("电子签约率", "迁移率", "context", "载流子/漂移/散射/掺杂/半导体"),
        ("唱片", "衬偏", "context", "衬底/偏压/体效应/亚阈/结/MOS"),
        ("衬片", "衬偏", "context", "衬底/偏压/体效应/亚阈/结/MOS"),
        ("衬边", "衬偏", "context", "衬底/偏压/体效应/亚阈/结/MOS"),
        ("剪薄", "减薄", "context", "晶圆/工艺/抛光/硅片/背面"),
        ("夹带", "价带", "context", "导带/禁带/能带/带隙/跃迁"),
        ("导弹", "导带", "context", "价带/禁带/能带/带隙/跃迁"),
        ("倒带", "导带", "context", "价带/禁带/能带/带隙/跃迁"),
        ("反片", "反偏", "context", "正偏/二极管/导通/PN/结/死区"),
        # （构造→沟道 裁排：构造=器件课域内生产性真词（「结的构造」与沟道语境
        #  同段共现），同课双向碰撞绝对禁入（DC→DCA 同律），登记不收。）
        ("过道", "沟道", "context", "MOS/晶体管/衬底/栅/反型/导电/电流"),
        ("原路", "源漏", "context", "电流/晶体管/MOS/导通/沟道"),
        ("勺子", "少子", "context", "注入/复合/多子/载流子/基区/扩散"),
    ),
    # —— memory-tech（存储器技术；704638/709346/756364 三讲全读语料）——
    "memory-tech": (
        ("税穿", "隧穿", "always", ""),
        ("碎穿", "隧穿", "always", ""),
        ("碎栓", "隧穿", "always", ""),
        ("隧栓", "隧穿", "always", ""),
        ("氟获", "俘获", "always", ""),
        ("琥过", "俘获", "always", ""),
        ("彩集", "电荷", "always", ""),
        ("拆集", "电荷", "always", ""),
        ("猜集", "电荷", "always", ""),
        ("恰集", "电荷", "always", ""),
        ("干码", "氮化硅", "always", ""),
        ("凯利市", "SK 海力士", "always", ""),
        ("俯卧", "俘获", "context", "电荷/陷阱/电子/栅/氧化层"),
        ("副店", "俘获", "context", "电荷/陷阱/电子/栅/氧化层"),
        ("新年主", "新型存储器", "context", "存储/RRAM/PCM/相变/阻变"),
        ("佛山", "浮栅", "context", "Flash/电荷/擦除/存储/闪存/栅"),
        ("浮山", "浮栅", "context", "Flash/电荷/擦除/存储/闪存/栅"),
        ("长城", "长江存储", "context", "NAND/闪存/国产/三维/晶圆/厂商/PCM"),
        ("长春", "长江存储", "context", "NAND/闪存/国产/三维/晶圆/厂商/PCM"),
        ("凯翔", "铠侠", "context", "NAND/闪存/东芝/日本/存储"),
        ("主变", "阻变", "context", "RRAM/相变/电阻/非易失/忆阻/新型"),
        ("电瓶", "电压", "context", "毫伏/电位/偏压/位线/加电/读出"),
        ("电影", "电压", "context", "毫伏/电位/偏压/位线/加电/读出"),
    ),
    # —— new-computing（新型计算范式；702084/708045 两讲全读语料）——
    "new-computing": (
        ("探测 l", "Tensor Core", "always", ""),
        ("福建的住房", "浮点的除法", "context", "除法/乘法/运算/指令/流水线/向量"),
        ("strike", "stride", "context", "向量/步长/访存/数组/循环"),
        ("factor", "vector", "context", "向量/指令/运算/乘加/SIMD"),
        ("internet element", "interleave elements", "context", "交错/存储体/访存/数组/元素"),
        ("historic career", "systolic array", "context", "阵列/脉动/矩阵/乘加/TPU"),
        ("motor reading", "multithreading", "context", "线程/SMT/并发/超标量"),
        ("探测控", "Tensor Core", "context", "张量/深度学习/GPU/矩阵/算力"),
        # （扩大→CUDA 裁排：扩大=本课域内高频生产性真词（「扩大生态」与 CUDA
        #  语境同段共现实测），同课双向碰撞=DC→DCA 同律绝对禁入，登记不收。）
        ("千位", "千问", "context", "模型/大模型/部署/推理/作业/阿里"),
        ("拉马", "LLaMA", "context", "模型/大模型/部署/推理/Meta/开源"),
        ("老王", "老黄", "context", "英伟达/GPU/显卡/黄仁勋"),
    ),
    # —— analog-testing（模拟电路测试原理；698875/704478/709188 三讲全读语料）——
    "analog-testing": (
        ("补灵", "补零", "always", ""),
        ("食欲绝", "时域截断", "always", ""),
        ("空克", "空客", "always", ""),
        ("哈毛尼克的拖鞋", "总谐波失真", "always", ""),
        ("双函数", "窗函数", "context", "汉宁/矩形/截断/泄漏/频谱"),
        ("传函数", "窗函数", "context", "汉宁/矩形/截断/泄漏/频谱"),
        ("半年窗", "汉宁窗", "context", "截断/泄漏/频谱/平滑/矩形"),
        ("焊接窗", "汉宁窗", "context", "截断/泄漏/频谱/平滑/矩形"),
        ("食欲阶段", "时域截断", "context", "截断/DFT/频谱/泄漏/窗"),
        ("审讯员", "史密斯圆图", "context", "阻抗/匹配/反射/归一化/导纳"),
        # （神经元→史密斯圆图 裁排：神经元=本课嘉宾讲（生物医疗芯片）正当
        #  术语（神经化学/神经元信号），同课双向碰撞绝对禁入，登记不收。）
        ("实网", "矢网", "context", "网分/矢量/标量/网络分析仪/检波"),
        ("十步", "实部", "context", "虚部/阻抗/圆图/电阻/导纳"),
        ("企业参数", "S 参数", "context", "微波/网分/散射/端口/网络分析仪"),
        ("mass interference", "mains interference", "context", "工频/干扰/日光灯/赫兹"),
        ("photo place", "PPG", "context", "心率/光电/脉搏/血氧/容积"),
        ("跨组放大器", "跨阻放大器", "context", "TIA/电流/反馈/噪声/光电"),
        ("auto lab", "Autolab", "context", "电化学/滴定/pH/工作站"),
        ("skype", "SCPI", "context", "指令/程控/VISA/仪表/命令"),
        ("driving red lag", "driven right leg", "context", "共模/心电/工频/电极"),
    ),
}

# 课程键 ← 课程标题子串闭集（子串包含即命中；多命中取首个=表序即优先级）。
# 未命中/空标题 → ""（课程谓词面整体不生效）。
_COURSE_TITLE_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("digital-ic", ("数字集成电路",)),
    ("device-physics", ("半导体器件",)),
    ("memory-tech", ("存储器",)),
    ("new-computing", ("新型计算",)),
    ("analog-testing", ("模拟电路测试",)),
)


def resolve_course_key(course_title: str) -> str:
    """课程标题 → 课程级谓词键（子串命中；未命中/空=空串=fail-closed）。"""
    title = str(course_title or "")
    if not title:
        return ""
    for key, hints in _COURSE_TITLE_HINTS:
        if any(hint in title for hint in hints):
            return key
    return ""

GLOSSARY_A1_CHANGELOG = (
    "V010-CONTENT-FIX-1：弃用 g极→基极（栅极合法缩写真词禁入违规）；"
    "偏结→PN结 加超串守卫（反偏结/正偏结 误伤实证）。",
    "V010-CONTENT-FIX-2（R 组）：度越/平响 加比较级·超串守卫；N正 补小写形 "
    "n正；新增 重餐→重掺；基片→基区 收窄为 基片电阻→基区电阻（RBB 语境）；"
    "电位控制 降 context 级（电荷/注入/开关）；空缺/共涉及 语境词表扩充"
    "（少子/电流/准能级；共射/截止频率）；电平转换→电光转换 加 md 句级"
    "语境词门（光电/探测/转换效率）。",
    "V010-NIGHT-SUBTITLE-1（chengdian 族真空档补档）：新增 亚阈值成电路→"
    "亚阈值漏电流/亚阈值成电→亚阈值漏电/交台成电→交给台积电（always）+"
    "一般成电→一般成立（context：前提/假设/近似/推导/条件/情况/通常）；"
    "裸形 成电/成电平/成电容/不成电 多靶+X成+电* 边界碰撞不入自动面。",
    "V010-SEMESTER-CLOSEOUT-1（chengdian-2 族 708541 返工补档）：新增 亚阈值"
    "成电成电→亚阈值漏电放电/锁存器成电平→锁存器受电平/流程更成电→流程更成熟/"
    "工具成电度→工具成熟度/数字集路→数字集成电路/错误成电→错误放电/主要成电"
    "来自→主要漏电来自/逻成电路→逻辑电路（全 always，字幕+生成两面同源；逐对"
    "读法核实与先例引证见 SUBTITLE_ASR_REPAIR_PAIRS 块注）；裸形禁入与多靶"
    "纪律不变。",
    "NACHUAN-CONSUME-1（纳川五课程反哺批，2026-11-23）：新增 always 伪词形"
    "约 115 对（宇飞门/寄算/斯比特/斜波/ICBU/超相移因子族/快捷密码器/GIDL 族/"
    "d ram/柴机电→台积电/柔哈锰→Rowhammer 等）+context 真词错形约 70 对"
    "（反应器→反相器/争议→增益/内存→内阻/招生→噪声/辐照器件→浮栅器件等，"
    "讲域锚同段才替换）；两面同源，生成面额外收目标侧带数字/连字符的对"
    "（4-bit/S21/1T1C/Intel 1103/high-k 等——字幕面被 _protected_change 无 "
    "alternate 硬门拦截，md 面无此守卫且错形全伪词形零误伤）。多靶/边界碰撞/"
    "同形不同映射（机蓄/扩展长度/反相裸形/三极/单字真词高频族）登记不入；"
    "逐对证据与排除清单=archive/external-artifacts/top-model-results-20260930/"
    "product-nachuanconsume-result-20261123.md。",
    "DICT-MERGE-1（纳川批次 2+3 R9 全文深读勘误账合流，2026-11-24）："
    "①新增全局面 always 伪词形 69 对（时钟馈通四写法/监旅馆·晶灵馆→场效应"
    "晶体管/多金针刀植用于局部溃疡→多晶硅只适用于局部互连/库大族→CUDA/"
    "汉宁窗族/史密斯圆图族/FB-VERIFY 双证的 r sic k→ISSCC 等），字幕+生成"
    "两面同源；②落地课程级谓词面 COURSE_SUBTITLE_REPAIR_PAIRS+"
    "COURSE_GENERATION_REPAIR_PAIRS（五课 117 对字幕面+40 对生成面：真词/"
    "两字组合形双门〔课程门+语境门〕，如 唱片→衬偏/勺子→少子/佛山→浮栅/"
    "电影→电压/扩大→CUDA/千位→千问——跨课零触，未命中课程键=fail-closed "
    "零行为变化）；③三冲突项（机蓄/扩展长度/反相裸形）维持总控裁决排除；"
    "④FB-VERIFY-01 无法复核 3 组（三质糖/eTER/eTR/拟电）与存疑/多靶/数字/"
    "人名族登记不入；逐对证据与排除清单=archive/external-artifacts/"
    "top-model-results-20260930/product-dictmerge-result-20261124.md。",
)


def _replace_dict_form_guarded(text: str, wrong: str, target: str) -> str:
    """带超串守卫的单对替换（守卫=前驱字符黑名单，命中则跳过该处替换）。"""
    guards = _SUBTITLE_PAIR_SUPERSTRING_GUARDS.get(wrong)
    if not guards:
        return _replace_dict_form(text, wrong, target)
    if _ASR_ASCII_FORM_RE.fullmatch(wrong):
        pattern = rf"(?<!{'|'.join(guards)}){re.escape(wrong)}"
        return re.sub(pattern, target, text, flags=re.IGNORECASE)
    pattern = rf"(?<!{'|'.join(guards)}){re.escape(wrong)}"
    return re.sub(pattern, target, text)


def _resolve_subtitle_repair_pairs(
    course_key: str = "",
) -> tuple[tuple[str, str, str], ...]:
    """合并内建闭集、课程级谓词面与 env 词典为 (错形, 正形, 语境) 三元组。

    ``course_key``（resolve_course_key 产物）命中时并入该课程的谓词对
    （DICT-MERGE-1）；空串=仅全局面+env（旧行为逐位不变）。去重保序后统一
    过闭环/对撞/自含守卫（与 resolve_asr_dict 同律，作用面=合并全集）：
    错形∈任何对的正形、正形∈任何对的错形、错形⊂正形 → 相关对整对弃用
    （替换不得成链/互毁/自复制）。env 与内建冲突=fail-closed；课程对与
    全局面冲突同理 fail-closed（fail-closed 弃用面=该课程合并集）。
    """
    pairs: list[tuple[str, str, str]] = []
    for wrong, right, tier, context in SUBTITLE_ASR_REPAIR_PAIRS:
        pairs.append((wrong, right, "" if tier == "always" else context))
    for wrong, right, tier, context in COURSE_SUBTITLE_REPAIR_PAIRS.get(course_key, ()):
        pairs.append((wrong, right, "" if tier == "always" else context))
    for wrong, target in resolve_asr_dict():
        pairs.append((wrong, target, ""))
    deduped: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            deduped.append(pair)
    if not deduped:
        return ()
    wrongs = {wrong for wrong, _, _ in deduped}
    targets = {target for _, target, _ in deduped}
    return tuple(
        (wrong, target, context)
        for wrong, target, context in deduped
        if wrong not in targets
        and target not in wrongs
        and wrong not in target
    )


def _apply_asr_dict_pass(
    segments: list[dict[str, Any]], course_key: str = ""
) -> list[dict[str, Any]]:
    """ASR 直配词典替换（A7-ROUTER-P1 + V010-SUBTITLE-BODY-1 扩容）。

    词典面=内建字幕闭集（SUBTITLE_ASR_REPAIR_PAIRS）∪ 课程级谓词面
    （COURSE_SUBTITLE_REPAIR_PAIRS，按 ``course_key`` 命中并入；DICT-MERGE-1）
    ∪ env 词典，逐段逐对替换，受保护形变化回退。守卫链（宁脏勿错，与主
    通道同源）：①受保护形多重集变化即该对回退（_protected_change 无
    alternate 硬门——公式/数字/否定面永不入确定性替换，此类修复归 term 深
    校对 LLM 通道）；②纯 ASCII 错形整词边界守卫；③context 对须本段出现
    任一语境词（真词错形的讲域锚门；课程级真词对=课程门+语境门双门）；
    ④加载期闭环/对撞/自含守卫（_resolve_subtitle_repair_pairs，作用面=
    合并全集）。改动段标记 ``applied-asr-dict``（词表通道随后改写时以其
    状态覆盖，单段单状态）。词典空 → 原样返回（同一列表对象，零行为变化）。
    """
    pairs = _resolve_subtitle_repair_pairs(course_key)
    if not pairs:
        return segments
    from .llm import _protected_change  # 迟绑定：llm 顶层已导入本模块

    output: list[dict[str, Any]] = []
    for segment in segments:
        text = str(segment.get("text") or "")
        replaced = text
        for wrong, target, context in pairs:
            if context and not any(word in replaced for word in context.split("/")):
                continue
            candidate = _replace_dict_form_guarded(replaced, wrong, target)
            if candidate == replaced:
                continue
            if _protected_change(replaced, candidate, ""):
                continue
            replaced = candidate
        if replaced == text:
            output.append(segment)
            continue
        updated = dict(segment)
        updated["text"] = replaced
        updated["correction"] = ASR_DICT_APPLIED_STATUS
        output.append(updated)
    return output


def apply_glossary(
    segments: list[dict[str, Any]],
    glossary: tuple[str, ...],
    course_title: str = "",
) -> list[dict[str, Any]]:
    """讲内一致的术语纠错；改动段标记 applied-glossary（第八校对态）。

    RXFIX-1：配对准入加双守卫——讲内优势形（≥8 次）与源语料保护形（课件
    OCR/课程名含该串）一律不按错拼变体处理（37355 术语系统性误替换根修）。

    A7-ROUTER-P1（2026-10-31）：ASR 直配词典（env ``COURSELENS_ASR_DICT_FILE``，
    操作员人工分级高置信闭集）在词表通道之前先行；词典与词表证据链相互
    独立（词表空、词典有 → 词典照常生效；词典空 → 与旧路径逐位等价）。

    DICT-MERGE-1（2026-11-24）：``course_title`` 非空且命中课程键时并入该
    课程的谓词词对（COURSE_SUBTITLE_REPAIR_PAIRS）；空/未命中 → 旧行为
    逐位不变（课程面整体缺席=零行为变化）。
    """
    if not segments:
        return segments
    segments = _apply_asr_dict_pass(segments, resolve_course_key(course_title))
    if not glossary:
        return segments
    from .llm import _protected_change  # 迟绑定：llm 顶层已导入本模块

    source_corpus = _source_corpus(glossary)
    # 第一遍：统计每个错拼变体的全讲出现次数；只接受能唯一映射到词表词的
    # 串（等距多词=无证据不成对）；优势形/源语料形禁配对（RXFIX-1）。
    piece_terms: dict[str, set[str]] = {}
    piece_counts: Counter = Counter()
    for segment in segments:
        text = str(segment.get("text") or "")
        for piece, term in _candidate_variants(text, glossary):
            piece_terms.setdefault(piece, set()).add(term)
            piece_counts[piece] += text.count(piece)
    trusted = {
        piece: next(iter(terms))
        for piece, terms in piece_terms.items()
        if len(terms) == 1
        and piece_counts[piece] >= _MIN_VARIANT_OCCURRENCES
        and not _piece_blocked_as_variant(piece, source_corpus, piece_counts[piece])
    }
    if not trusted:
        return segments

    # 第二遍：整讲统一替换；受保护形变化一律回退。
    output: list[dict[str, Any]] = []
    for segment in segments:
        text = str(segment.get("text") or "")
        replaced = text
        for piece, term in trusted.items():
            replaced = replaced.replace(piece, term)
        if replaced == text or _protected_change(text, replaced, ""):
            output.append(segment)
            continue
        updated = dict(segment)
        updated["text"] = replaced
        updated["correction"] = GLOSSARY_APPLIED_STATUS
        output.append(updated)
    return output


# V010-WORKER-QUAL-1（2026-10-26，W3 术语讲内混用）：总结 markdown 的讲内
# 同文种变体统一——与 apply_glossary 同一 trusted-pairing 纪律（唯一映射+
# 全文出现≥2），作用面=单条文本（markdown/doc 字段）。跨文种混用（Kirk↔科克）
# 编辑距离无法配对，走提示词统一指令（llm._STEM_TEACHING_RULES）。
_UNIFY_TEXT_MIN_OCCURRENCES = 2


def unify_text_terms(
    text: str,
    glossary: tuple[str, ...],
    *,
    source_corpus: str | None = None,
    evidence_text: str | None = None,
) -> str:
    """单条文本的讲内术语变体统一（确定性、零 token、零外联）。

    只在中文连续段内配对（LaTeX/代码/英文天然不在替换面）；变体须唯一映射到
    词表词且全文出现≥2 次（一次出现宁留原样=宁漏勿错删）。glossary 空=原样
    返回（零行为变化）。

    RXFIX-1：双守卫与 apply_glossary 同源——优势形（≥8 次）与源语料保护形
    （课件/课程名含该串）一律不改写。``source_corpus`` 显式传参供 create_summary
    透传（其内部已把词表展平成普通列表，属性会丢失）；缺省读词表自带属性。

    RXFIX-3（2026-10-29，669766 掷1 残留伤型根修）：``evidence_text``=讲内转写
    全文时两道升级——
    ①优势形守卫计频口径改为讲内转写（docstring「讲内」语义的真实现：老师真实
    说的词形以转写为准；修 RXFIX-1 实现按「被统一文本内部」计频的口径错位，
    该错位下提示词偏置先稀释 md 内词形、守卫随即失守）；
    ③方向守卫（新增）：piece 转写有证（>0）而目标词转写零证（=0）→ 禁替换
    （课件专属词永不「改正」老师真实说出的词；37355 实证伤型=电平〔课件词，
    转写 0 次〕整改电路/水平/电导/电阻〔口语词，转写 6/…次〕）。合法纠错向
    不受影响：OCR 字形变体（变換）转写零证、目标（变换）转写有证，方向守卫
    不触发。``evidence_text`` 缺省 None=零行为变化（兼容旧调用方与测试）。"""
    if not text or not glossary:
        return str(text or "")
    corpus = str(source_corpus) if source_corpus else _source_corpus(glossary)
    evidence = str(evidence_text or "")
    # RXESCAPE-1（2026-10-30，653998 掷2 活体实证补强）：无课件语料（payload/
    # env 词表、transcript-only 讲）时以讲内转写为保护语料兜底——老师真实说出
    # 的词形绝不被低证近形课件词「改正」。掷2 残留 31 处即此通道：电源/电池/
    # 电光/电路族全部转写有证（4/2/5/5 次）而低于优势形阈值、目标「电平」转
    # 写偶证 2 次令方向守卫失效、真实词形带串边界令片段守卫失效。合法纠错不
    # 受影响：OCR 字形变体/模型错拼（变換、厄早效应）从不在转写中出现=不受
    # 保护，照常统一（语音= ground truth，词形纠错只修「没被说出来的写法」）。
    if not corpus and evidence:
        corpus = evidence
    source = str(text)
    counts: Counter = Counter()
    piece_terms: dict[str, set[str]] = {}
    for run in re.findall(r"[\u4e00-\u9fa5]{2,}", source):
        for piece, term in _candidate_variants(run, glossary):
            # RXESCAPE-1（2026-10-30，653998 掷2 重放实证）：摘要面只做同长替换
            # 配对——插入/删除向（piece 比 term 长 1，如「极型层→型层」删「极」、
            # 「转换→换」类）在本面只产生长词内部伪影删除，无实证合法纠错形
            # （本面合法修复全部同长：变換→变换/厄早效应→厄利效应/电子→电平）；
            # 字幕面 apply_glossary 保留插入/删除（ASR 漏字向，其自有守卫裁量）。
            if len(piece) != len(term):
                continue
            piece_terms.setdefault(piece, set()).add(term)
            counts[piece] += run.count(piece)
    evidence_counts: dict[str, int] = {}
    if evidence:
        for piece, piece_terms_set in piece_terms.items():
            evidence_counts[piece] = evidence.count(piece)
            for term in piece_terms_set:
                evidence_counts.setdefault(term, evidence.count(term))
    trusted = {}
    for piece, piece_terms_set in piece_terms.items():
        if len(piece_terms_set) != 1:
            continue
        term = next(iter(piece_terms_set))
        if counts[piece] < _UNIFY_TEXT_MIN_OCCURRENCES:
            continue
        if _piece_blocked_as_variant(piece, corpus, counts[piece]):
            continue
        if evidence:
            # RXFIX-3 ①优势形守卫计频口径：讲内（转写）≥8=老师真实词形，绝不改写。
            if evidence_counts.get(piece, 0) >= GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES:
                continue
            # RXFIX-3 ③方向守卫：口语有证词不被转写零证词「改正」。
            if evidence_counts.get(piece, 0) > 0 and evidence_counts.get(term, 0) == 0:
                continue
            # RXESCAPE-1 ④零证片段守卫：piece 在被统一文本中的每次出现都严格
            # 嵌入更长中文串（前后紧邻汉字、无一处处于串边界）=滑窗内部伪影，
            # 禁改写。典型伤型=课件近形词的内部片段改写正确词——685785 实证：
            # 电中性区→电平性区×2（piece「电中」转写 0 次）；653998 活体复掷
            # 再实证（2026-10-30 22:1x 掷）：光电转换→光电平换（piece「电转」
            # 、「电平」转写偶证 2 次——嵌入形态本身即判据，不要求双零证）。
            # 既有优势形（<8）与方向守卫（piece 0 证不触发）对该形态不设防。
            # 合法纠错向不受影响：字形/近形变体（变換→变换、厄早效应→厄利效
            # 应）在文本中存在串边界出现（行首/标点/拉丁邻接），守卫不触发——
            # 判别特征=伪影只以嵌入形存在（宁漏勿错：纯嵌入形的真变体让渡）。
            if _piece_always_embedded(piece, source):
                continue
        trusted[piece] = term
    if not trusted:
        return source
    replaced = source
    for piece, term in trusted.items():
        replaced = replaced.replace(piece, term)
    return replaced


def _evidence_dominant_pieces(evidence: str, glossary_set: set[str]) -> dict[str, int]:
    """转写内出现 ≥GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES 次的词形闭集
    （RXESCAPE-1 注入影子用）。影子候选不限于词表内近形——653998 活体实证
    （2026-10-30 22:1x 掷）：payload 课程记忆词表含「电平」而缺「电流」，
    仅查表内兄弟漏影，「电平」以权威名义入表=模型侧 58 处近形清洗通道。"""
    counts: Counter = Counter()
    for run in re.findall(r"[\u4e00-\u9fa5]{2,}", evidence):
        for size in range(_MIN_TERM_CHARS, _MAX_TERM_CHARS + 1):
            for start in range(0, len(run) - size + 1):
                counts[run[start:start + size]] += 1
    return {
        piece: count
        for piece, count in counts.items()
        if count >= GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES and piece not in glossary_set
    }


def filter_prompt_terms(terms, evidence_text: str | None) -> tuple[str, ...]:
    """提示词注入面的近形影子词过滤（RXESCAPE-1，模型侧偏置通道收口）。

    背景：注入面把词表以「术语写法以 glossary 表为准」的权威清单带给生成
    模型；与讲内优势口语词编辑距离 ≤1 的低证课件词（37355 实证：电平〔转写
    2 次〕vs 电流〔150 次〕）会被模型当成「权威写法」对口语词做近形「规范
    化」——重灾三讲的生成侧替换即此通道（RXFIX-3 只滤了转写零证词，转写偶
    证的近形课件词仍入表）。影子候选=①词表内编辑距离 ≤1 的转写优势形兄弟，
    ②转写自身 ≥GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES 次的词形（653998 活
    体实证：payload 词表含「电平」缺「电流」，仅查表内兄弟漏影）。自身即优
    势形（≥8 次）的词恒保留；被影子剔除只损失「权威写法提示」收益、无改写
    方向（保守侧=宁漏勿错；副作用=与高频常用词近形的低证术语让渡注入，
    如「变换」vs 高频「变化」，由守卫与 gate_F 监控）。机械 unify 兜底面
    不受影响（其自有优势形/方向/零证片段三重守卫）。``evidence_text`` 空=
    原样返回（零行为变化）。
    """
    term_list = [str(term).strip() for term in (terms or ()) if str(term).strip()]
    evidence = str(evidence_text or "")
    if not term_list or not evidence:
        return tuple(term_list)
    counts = {term: evidence.count(term) for term in term_list}
    dominant_pieces = _evidence_dominant_pieces(evidence, set(term_list))

    def _shadowed(term: str) -> bool:
        if counts[term] >= GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES:
            return False
        threshold = _GLOSSARY_PROMPT_SHADOW_RATIO * counts[term]
        for sibling in term_list:
            if sibling != term and counts[sibling] >= GLOSSARY_DOMINANT_FORM_MIN_OCCURRENCES \
                    and counts[sibling] >= threshold and _within_edit_distance(term, sibling):
                return True
        for piece, count in dominant_pieces.items():
            if count >= threshold and _within_edit_distance(term, piece):
                return True
        return False

    return tuple(term for term in term_list if not _shadowed(term))


# TERMGEN1-1（2026-10-31，A4 总结细读定谳的生成侧新族错转输出修复门）：md 定稿
# 闭集词对修复。判据依据=night1031-a4sumread findings.json dim2_terms 逐讲实证
# +本道 classify.py 活体复测（转写/注入表/产物三面频次）。两类守卫：
#   always   —— 错形为本课域无任何合法用法的伪词形/错术语搭配（反相偏置/反相
#              饱和电流/反相关断=字幕级映射过用已把错形写进转写，转写守卫对它
#              们失效，故无证据门、按搭配级无条件修复；其余为纯伪词形）；
#   evidence —— 错形在合法汉语中可能另有用法（物件/原型层/路设等），修复须过
#              R5 计数证据双向门：错形转写零证 且 正形转写 ≥2 次（老师真说出
#              的正形=修复方向的讲内证据；证据缺席=只漏不修，宁漏勿错）。
# 边界纪律：pattern 一律带负向先行（防合法超串误伤：条件原理/条件原子/路设计/
# 原次序/层效应），长度长者优先（人稳定义 先于 稳定义）；本面只修 md 生成产物，
# 绝不回写字幕转写（字幕面守卫语义不变）。
GENERATION_TERM_REPAIR_PAIRS: tuple[tuple[str, str, str], ...] = (
    # —— always：错术语搭配（字幕级「反向→反相」映射过用的产物残留；搭配级
    #    在任何课域都非合法术语，无条件修复）——
    ("反相饱和电流", "反向饱和电流", "always"),
    ("反相饱和", "反向饱和", "always"),
    ("反相偏置", "反向偏置", "always"),
    ("反相关断", "反向关断", "always"),
    # —— always：纯伪词形（错形在任何汉语语境无合法用法）——
    ("电平性区", "电中性区", "always"),
    ("人稳定义", "人为定义", "always"),
    ("稳定义", "的定义", "always"),
    ("反相对", "相对", "always"),
    ("条件原(?!理|始|则|化|子)", "条件下", "always"),
    ("晶体器", "晶体管", "always"),
    ("层效电路", "等效电路", "always"),
    ("电体器", "电容器", "always"),
    ("反体器", "反相器", "always"),
    ("逻体器件", "逻辑器件", "always"),
    ("隧穿体器件", "隧穿器件", "always"),
    ("探体器", "探测器", "always"),
    ("发体器件", "发光器件", "always"),
    ("激体器", "激光器", "always"),
    # —— always：CONTENTFIX-FINAL-1 新裁对（findings 新族逐对语料实证后收录；
    #    wrong 侧全为伪词形=转写零证+语境核实损伤；right 侧整词或成分词转写有证；
    #    顺序纪律=具体长形一律先于文末孤形兜底对，防「场效体器件→场效器件」式嵌套）——
    ("场效体器件", "场效应器件", "always"),
    ("双极体器件", "双极型器件", "always"),
    ("单极体器件", "单极型器件", "always"),
    ("典体器件", "典型器件", "always"),
    ("缩体器件", "缩小器件", "always"),
    ("减体器件", "减小器件", "always"),
    ("新体器件", "新型器件", "always"),
    ("原体器件", "原型器件", "always"),
    ("整体器件", "整流器件", "always"),
    ("结体器件", "结型器件", "always"),
    ("并体器件", "并将器件", "always"),
    ("摩尔定律体器件", "摩尔定律与器件", "always"),
    ("课程定位体器件", "课程定位与器件", "always"),
    ("想要体器件", "想要的器件", "always"),
    ("半导体器部(?!分)", "半导体器件", "always"),
    ("径艺", "工艺", "always"),
    ("集成电路设(?!计|施|置|备)", "集成电路设计", "always"),
    ("(?<!集)电路设(?!计|施|置|备)", "电路设计", "always"),
    ("链路设(?!计|施|置|备)", "链路设计", "always"),
    # 上下文锚定体区对：体器 孤形仍属下方检测专供不修；仅 md 自证语境
    # （「体器（基区中性区）」「形式为体器平衡少子浓度」）收窄修复，零全局风险。
    ("体器（基区", "体区（基区", "always"),
    ("体器平衡少子", "体区平衡少子", "always"),
    # 孤形组合族兜底（置于本块最后）：先具体后孤形；半导/晶/固 前置排除合法超串
    # （半导体器件/晶体器件/固体器件）。
    ("(?<!半导)(?<!晶)(?<!固)体器件", "器件", "always"),
    # —— always：SEMESTER-CLOSEOUT-1 chengdian-2 族（708541 摘要面返工补档，
    #    2026-11-23）——来源与逐对读法核实/先例引证见字幕面 SUBTITLE_ASR_REPAIR_
    #    PAIRS 块注（V010-SEMESTER-CLOSEOUT-1）；本块=同一错形族的生成产物 md
    #    修复通道（TERMGEN1-1 漏斗，llm.py 定稿面），与字幕面逐对同源。顺序
    #    纪律：亚阈值成电成电 先于 亚阈值成电。
    ("亚阈值成电成电", "亚阈值漏电放电", "always"),
    ("亚阈值成电", "亚阈值漏电", "always"),
    ("锁存器成电平", "锁存器受电平", "always"),
    ("流程更成电", "流程更成熟", "always"),
    ("工具成电度", "工具成熟度", "always"),
    ("数字集路", "数字集成电路", "always"),
    ("错误成电", "错误放电", "always"),
    ("主要成电来自", "主要漏电来自", "always"),
    ("逻成电路", "逻辑电路", "always"),
    # —— always：纳川反哺批（NACHUAN-CONSUME-1，2026-11-23）——五课程反哺
    #    文件（Nachuan/docs/study/cl-feedback-*，人工核实级错误语料）伪词形
    #    错转，与字幕面 SUBTITLE_ASR_REPAIR_PAIRS 纳川批两面同源；本面额外
    #    收目标侧带 ASCII 数字/连字符的对（4-bit/S21/Channel 1/2π/USB-C/
    #    McCulloch-Pitts/1T1C/Intel 1103/3101/high-k/ΔΣ/3D DRAM）——字幕面
    #    同对被 _protected_change 无 alternate 硬门拦截（替换引入受保护形
    #    =宁脏勿错拒改），本面无该守卫且 md 为学生阅读面、错形全为伪词形
    #    （本课域与日常汉语均无合法用法）零误伤。真词错形（争议/视频/内存
    #    /招生等）不入本面（本面无语境门机制，字幕面 context 对管辖字幕；
    #    md 面此类错形遗留候总控另议）。纯 ASCII 错形带 \b 整词边界；顺序
    #    纪律：u sB c 先于 u sB。
    ("宇飞门", "与非门", "always"),
    ("语飞文", "与非门", "always"),
    ("货飞门", "或非门", "always"),
    ("双网台旗键", "双稳态", "always"),
    ("双锁效应", "闩锁效应", "always"),
    ("斯比特", "4-bit", "always"),
    ("白它指", "β值", "always"),
    ("永元区", "有源区", "always"),
    ("寄算", "计算", "always"),
    ("\bASQ\b", "LSQ", "always"),
    ("michael toppeit", "McCulloch-Pitts", "always"),
    ("配备s点", "Dennard scaling", "always"),
    ("risgo往fiscook变", "从 RISC 往 CISC 变", "always"),
    ("\bcyclar\b", "cycle", "always"),
    ("\bdepedar\b", "decoder", "always"),
    ("pipe兰", "pipeline", "always"),
    ("l 牧", "李沐", "always"),
    ("s lam", "SRAM", "always"),
    ("lars filar", "register file", "always"),
    ("新one delta", "ΔΣ", "always"),
    ("\bSYS one\b", "S21", "always"),
    ("\bfree equation\b", "Friis equation", "always"),
    ("china一", "Channel 1", "always"),
    ("\bkiatness\b", "Cadence", "always"),
    ("\bIRegulator\b", "regulator", "always"),
    ("\bIRegulation\b", "regulation", "always"),
    ("\bIRandom\b", "random", "always"),
    ("新校园", "信号源", "always"),
    ("胎帽的机制", "timeout 机制", "always"),
    ("r派", "2π", "always"),
    ("函数发射器", "函数发生器", "always"),
    ("阳历的损失", "良率的损失", "always"),
    ("皮肤一测", "频谱仪测", "always"),
    ("u sB c", "USB-C", "always"),
    ("u sB", "USB", "always"),
    ("s p a", "SPI", "always"),
    ("G p iB", "GPIB", "always"),
    ("MOSt Spite", "MOSFET", "always"),
    ("MOSplale", "MOSFET", "always"),
    ("MOSP配ad", "MOSFET", "always"),
    ("莫斯派", "MOSFET", "always"),
    ("N比ouse", "NMOS", "always"),
    ("P比ouse", "PMOS", "always"),
    ("B G T", "BJT", "always"),
    ("斜波", "谐波", "always"),
    ("斜坡失真", "谐波失真", "always"),
    ("天向争议", "天线增益", "always"),
    ("学习亏损", "路径损耗", "always"),
    ("发射集", "发射极", "always"),
    ("PNN G", "PN结", "always"),
    ("杯结", "PN结", "always"),
    ("带尽区", "耗尽区", "always"),
    ("\bICBU\b", "ICBO", "always"),
    ("IC B o", "ICBO", "always"),
    ("ic b u", "ICBO", "always"),
    ("\bIEBU\b", "IEBO", "always"),
    ("克苛下应", "柯克效应", "always"),
    ("苛刻相信", "柯克效应", "always"),
    ("可效应", "柯克效应", "always"),
    ("workbs效应", "韦伯斯特效应", "always"),
    ("工作bs", "韦伯斯特效应", "always"),
    ("欧利", "厄利", "always"),
    ("沃利电压", "厄利电压", "always"),
    ("已里电压", "厄利电压", "always"),
    ("基变效应", "集边效应", "always"),
    ("超象因子", "超相移因子", "always"),
    ("抛向因子", "超相移因子", "always"),
    ("超强影子", "超相移因子", "always"),
    ("朝向影子", "超相移因子", "always"),
    ("莱姆达", "λ", "always"),
    ("\blemda\b", "λ", "always"),
    ("发捷电容", "扩散电容", "always"),
    ("川大电流", "位移电流", "always"),
    ("E指数的酸碱方程", "E指数的扩散方程", "always"),
    ("拍型", "π型", "always"),
    ("拍形", "π型", "always"),
    ("生化钾", "砷化镓", "always"),
    ("铁链管", "铁电材料", "always"),
    ("铁链材料", "铁电材料", "always"),
    ("旗宽", "鳍宽", "always"),
    ("压抑值", "亚阈值", "always"),
    ("三氧层", "栅氧层", "always"),
    ("三电压", "栅电压", "always"),
    ("三压", "栅压", "always"),
    ("物理园区", "布里渊区", "always"),
    ("不二字曼", "玻尔兹曼", "always"),
    ("快捷密码器", "灵敏放大器", "always"),
    ("电视密码器", "地址译码器", "always"),
    ("session prior", "sense amplifier", "always"),
    ("sense of file", "sense amplifier", "always"),
    ("d ram", "DRAM", "always"),
    ("\bTIDL\b", "GIDL", "always"),
    ("\bGRPL\b", "GIDL", "always"),
    ("\bTraidl\b", "GIDL", "always"),
    ("g二dl", "GIDL", "always"),
    ("\bGRDO\b", "GIDL", "always"),
    ("eTEC", "1T1C", "always"),
    ("E P E C", "1T1C", "always"),
    ("aT E C", "1T1C", "always"),
    ("e T e c", "1T1C", "always"),
    ("一论里上", "eLearning 上", "always"),
    ("multified", "MOSFET", "always"),
    ("hige 帮定", "hybrid bonding", "always"),
    ("分母定律", "欧姆定律", "always"),
    ("C 幅零三", "Intel 1103", "always"),
    ("c 幺零三", "Intel 1103", "always"),
    ("c 三幺零", "Intel 3101", "always"),
    ("嗨k", "high-k", "always"),
    ("造成容限", "噪声容限", "always"),
    ("冒失管", "MOS管", "always"),
    ("读取经济管", "读取晶体管", "always"),
    ("串通漏电", "穿通漏电", "always"),
    ("光态电流", "关态电流", "always"),
    ("高槽电容", "沟槽电容", "always"),
    ("柴机电", "台积电", "always"),
    ("那勒纳德", "Dennard", "always"),
    ("阿必达", "尔必达", "always"),
    ("赫尔瑞斯特", "Hollerith", "always"),
    ("柔哈锰", "Rowhammer", "always"),
    ("航垂效应", "行锤效应", "always"),
    ("polysilecon", "polysilicon", "always"),
    ("\bITCO\b", "IGZO", "always"),
    ("浮栅金经馆", "浮栅晶体管", "always"),
    ("浮栅经济网", "浮栅晶体管", "always"),
    ("税端的电流密度", "隧穿的电流密度", "always"),
    ("原级复电", "源极附近", "always"),
    ("十一节气", "时域截取", "always"),
    ("三D ram", "3D DRAM", "always"),
    # —— always：纳川 R9 批（DICT-MERGE-1，2026-11-24）全局面镜像——
    #    与字幕面 R9 always 块逐对同源（伪词形，md 面零误伤）；ASCII 错形带
    #    \b 整词边界。课程级 always 镜像=COURSE_GENERATION_REPAIR_PAIRS
    #    （repair_generation_term_forms 按 course_title 并入）。
    ("石中溃通", "时钟馈通", "always"),
    ("时终亏通", "时钟馈通", "always"),
    ("时钟窥龙", "时钟馈通", "always"),
    ("时钟汇通", "时钟馈通", "always"),
    ("多金针刀植用于局部溃疡", "多晶硅只适用于局部互连", "always"),
    ("\bi war\b", "Elmore", "always"),
    ("叉八分", "插 buffer", "always"),
    ("监旅馆", "场效应晶体管", "always"),
    ("晶灵馆", "场效应晶体管", "always"),
    ("精灵馆", "场效应晶体管", "always"),
    ("晶灵管", "晶体管", "always"),
    ("现金率管", "晶体管", "always"),
    ("经力管", "晶体管", "always"),
    ("进灵管", "晶体管", "always"),
    ("经纬管", "晶体管", "always"),
    ("准分频电级", "准费米能级", "always"),
    ("分辨能级", "费米能级", "always"),
    ("分秘能级", "费米能级", "always"),
    ("反片节", "反偏结", "always"),
    ("能耐图", "能带图", "always"),
    ("浅馈潜困", "前馈旁路", "always"),
    ("拉姆德尔", "阿姆达尔", "always"),
    ("\bbuctor\b", "vector", "always"),
    ("\bveter\b", "vector", "always"),
    ("\bvetor\b", "vector", "always"),
    ("\bgalla\b", "scalar", "always"),
    ("\btyplan\b", "pipeline", "always"),
    ("喜坤秀", "serial", "always"),
    ("库大", "CUDA", "always"),
    ("固大", "CUDA", "always"),
    ("酷大", "CUDA", "always"),
    ("酷打", "CUDA", "always"),
    ("哭裆", "CUDA", "always"),
    ("\bgooda\b", "CUDA", "always"),
    ("my x sport", "MindSpore", "always"),
    ("teccer code", "Tensor Core", "always"),
    ("t e s l o l", "Tensor Core", "always"),
    ("sythoor ic array", "systolic array", "always"),
    ("systeoric car eer", "systolic array", "always"),
    ("motist reading", "multithreading", "always"),
    ("mottirddi ng", "multithreading", "always"),
    ("philicon graphs", "Silicon Graphics", "always"),
    ("james es cluck", "James Clark", "always"),
    ("pasass ca", "Pascal", "always"),
    ("x i x net", "AlexNet", "always"),
    ("发费率", "稀疏率", "always"),
    ("\bspecicity\b", "sparsity", "always"),
    ("mar log", "Verilog", "always"),
    ("\bparlioo\b", "Palo Alto", "always"),
    ("power vider", "power divider", "always"),
    ("power comber", "power combiner", "always"),
    ("rootion baluies", "resolution bandwidth", "always"),
    ("手动序源", "史密斯圆图", "always"),
    ("史密室员", "史密斯圆图", "always"),
    ("等阻源", "等电阻圆", "always"),
    ("高速接合测", "高速接口测试", "always"),
    ("by ad 耳猪", "bidirectional", "always"),
    ("s v s w", "VSWR", "always"),
    ("代词纪念", "DUT", "always"),
    ("代词基件", "DUT", "always"),
    ("分仪面", "频谱仪", "always"),
    ("判凝霜", "汉宁窗", "always"),
    ("碳林窗", "汉宁窗", "always"),
    ("翰林窗", "汉宁窗", "always"),
    ("\bmoduvate\b", "modulate", "always"),
    ("silicon photo multipyer", "SiPM", "always"),
    ("\bequlibium\b", "equilibrium", "always"),
    ("k s et", "Keysight", "always"),
    ("r sic k", "ISSCC", "always"),
    # —— evidence：错形另有合法用法，修复须过 R5 双向计数门 ——
    ("物件", "器件", "evidence"),
    ("原型层", "原子层", "evidence"),
    ("原次(?!序)", "层次", "evidence"),
    ("设构", "结构", "evidence"),
    ("路设(?!计|施|置)", "路径", "evidence"),
    ("优比", "有比", "evidence"),
    ("台成电", "台积电", "evidence"),
    ("成电率", "成品率", "evidence"),
    ("电平转换", "电光转换", "evidence"),
)

# V010-CONTENT-FIX-2（R2 限定）：evidence 对的 md 句级语境词门——错形另有
# 跨域真词读法（电平转换=数字电路 level shift），R5 证据门只保证「老师没
# 说过错形」，不保证 md 语义为正形（LA8 人裁项）；命中句须含任一语境词才
# 逐处替换（光电/探测/转换效率=光电课程域锚）。未列出的 evidence 对不受影响。
_GENERATION_TERM_CTX_EVIDENCE_PAIRS: dict[str, tuple[str, ...]] = {
    "电平转换": ("光电", "探测", "转换效率"),
}

# DICT-MERGE-1（2026-11-24，R9）：课程级谓词面的生成产物 md 通道。键=
# resolve_course_key(course_title)；值=(错形, 正形, 正则) 三元组，always
# 语义（课程内无条件修，错形全为课域伪词形/伪搭配，md 面零误伤），与字幕
# 面 COURSE_SUBTITLE_REPAIR_PAIRS 的 always 级逐对同源（context 级不入——
# 本面无语境门，与全局面纪律同源）。NC 两对连字符目标（fine-grained/
# coarse-grained）为生成面专有（字幕面被受保护形硬门拦截）。
COURSE_GENERATION_REPAIR_PAIRS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "digital-ic": (
        ("持续失踪", "时序与时钟", "always"),
        ("时序火", "时序弧", "always"),
        ("time me up", "时序弧", "always"),
        ("三级自对准", "栅级自对准", "always"),
        ("突通", "同步", "always"),
        ("u 零", "异步", "always"),
        ("异谷", "异步", "always"),
        ("延石", "延时", "always"),
        ("原喽", "有源区", "always"),
    ),
    "device-physics": (
        ("预值", "阈值", "always"),
        ("预室", "阈值", "always"),
        ("追张", "隧穿", "always"),
        ("肺敏", "费米", "always"),
        ("炸带", "价带", "always"),
        ("架带", "价带", "always"),
        ("勾道", "沟道", "always"),
        ("缸道", "沟道", "always"),
        ("烧子", "少子", "always"),
        ("切约率", "迁移率", "always"),
        ("蹭片", "衬偏", "always"),
        ("秤平", "衬偏", "always"),
        ("长江基金管", "场效应晶体管", "always"),
    ),
    "memory-tech": (
        ("税穿", "隧穿", "always"),
        ("碎穿", "隧穿", "always"),
        ("碎栓", "隧穿", "always"),
        ("隧栓", "隧穿", "always"),
        ("氟获", "俘获", "always"),
        ("琥过", "俘获", "always"),
        ("彩集", "电荷", "always"),
        ("拆集", "电荷", "always"),
        ("猜集", "电荷", "always"),
        ("恰集", "电荷", "always"),
        ("干码", "氮化硅", "always"),
        ("凯利市", "SK 海力士", "always"),
    ),
    "new-computing": (
        ("探测 l", "Tensor Core", "always"),
        ("fungry", "fine-grained", "always"),
        ("cospgreen", "coarse-grained", "always"),
    ),
    "analog-testing": (
        ("补灵", "补零", "always"),
        ("食欲绝", "时域截断", "always"),
        ("空克", "空客", "always"),
        ("哈毛尼克的拖鞋", "总谐波失真", "always"),
    ),
}


def _sentence_span(text: str, start: int, end: int) -> tuple[int, int]:
    """命中处的句子边界（。！？\n 分句），供句级语境词门取域锚。"""
    s = start
    while s > 0 and text[s - 1] not in "。！？\n":
        s -= 1
    e = end
    while e < len(text) and text[e] not in "。！？\n":
        e += 1
    return s, e
# 检测专供（gate_F 权威面已挂；修复面明确不碰——修复目标语境依赖或合法词，
# 自动修复会伤正当用法）：稳定值/伽马数/存器/半导〔非体〕/成电〔非集成电路〕/
# 体器〔孤形——上下文锚定两处（基区/平衡少子）除外，见上 CONTENTFIX 新裁对〕/
# 重掺〔非重掺杂语境〕/下降〔下标位〕/迁移〔相移位〕/做得〔做成·
# 得到位〕/电平衡/科克·柯格效应族。漏网由 probe gate_F 扩面观测，不静默。
_EVIDENCE_RIGHT_MIN_OCCURRENCES = 2


def repair_generation_term_forms(
    text: str, evidence_text: str | None, course_title: str = ""
) -> tuple[str, list[dict[str, Any]]]:
    """生成产物 md 的术语错转闭集修复（TERMGEN1-1；确定性、零 token、零外联）。

    只作用于生成产物定稿面（学生阅读面），与字幕面 apply_glossary /
    unify_text_terms 的转写守卫语义互不影响。``evidence_text``=本讲转写全文
    （R5 计数证据法：错形转写零证+正形转写有证才修 evidence 对；老师真实说出
    的词形永不因闭集修复被改）。``course_title``（DICT-MERGE-1）命中课程键时
    追加该课程的谓词对（COURSE_GENERATION_REPAIR_PAIRS，always 级；空/未
    命中=零行为变化）。返回 (修复后文本, 逐对修复计数清单)；无命中=原样
    返回（零行为变化）。检测专供族不入本面（见上注释）。
    """
    source = str(text or "")
    if not source:
        return source, []
    evidence = str(evidence_text or "")
    repairs: list[dict[str, Any]] = []
    repaired = source
    course_pairs = COURSE_GENERATION_REPAIR_PAIRS.get(resolve_course_key(course_title), ())
    for wrong, right, mode in (*GENERATION_TERM_REPAIR_PAIRS, *course_pairs):
        if mode == "evidence":
            if not evidence:
                continue
            wrong_re = re.compile(wrong)
            if len(wrong_re.findall(evidence)) or \
                    len(re.findall(re.escape(right), evidence)) < _EVIDENCE_RIGHT_MIN_OCCURRENCES:
                continue
            ctx_words = _GENERATION_TERM_CTX_EVIDENCE_PAIRS.get(wrong)
            if ctx_words:
                # V010-CONTENT-FIX-2：句级语境词门（逐处替换仅命中句含语境词者）
                gated: list[str] = []
                last = 0
                n_ctx = 0
                for m in wrong_re.finditer(repaired):
                    s, e = _sentence_span(repaired, m.start(), m.end())
                    if any(w in repaired[s:e] for w in ctx_words):
                        gated.append(repaired[last:m.start()])
                        gated.append(right)
                        last = m.end()
                        n_ctx += 1
                gated.append(repaired[last:])
                if n_ctx:
                    repaired = "".join(gated)
                    repairs.append({"wrong": wrong, "right": right, "count": n_ctx})
                continue
            pattern = wrong_re
        else:
            pattern = re.compile(wrong)
        hits = len(pattern.findall(repaired))
        if not hits:
            continue
        repaired = pattern.sub(right, repaired)
        repairs.append({"wrong": wrong, "right": right, "count": hits})
    return repaired, repairs
