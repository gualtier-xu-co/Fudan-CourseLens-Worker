"""课件页眉联系人 PII 过滤闸（V010-REVIEW-SECTION-1）。

背景（product-regenadj1-result-20261031.md 发现②）：ppt 时代旧版总结的
「上一章要点回顾」段原样携带课件页眉联系人面（姓名/邮箱/电话/内网地址），
transcript-only 新链顺带消除=脱敏正收益。本模块让跨讲复习素材通道在恢复
该功能的同时保持零 PII：闭集模式（邮箱/手机/座机/联系人键值对），客户端
注入前与 worker 消费前双侧同闸（纵深防御；远端老客户端不带闸时 worker 侧
兜底）。

纪律：纯函数零 IO；模式=闭集（不猜姓名 NER，宁漏勿错——正文公式/术语里
出现的数字串只有手机/座机两形才动）；共享包=客户端与 worker 双侧可导入
（llm.py 已有 shared.* 先例）。
"""

from __future__ import annotations

import re
from typing import Any

PII_REDACT = "[联系方式已隐去]"

# 邮箱（通用形态）
_PII_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# 中国大陆手机号（11 位，1[3-9] 开头，前后非数字）
_PII_MOBILE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
# 座机/区号形（0XX-XXXXXXXX / 0XXX-XXXXXXX / 连写）
_PII_LANDLINE_RE = re.compile(r"(?<!\d)0\d{2,4}[-—]?\d{7,8}(?!\d)")
# 联系人键值对（键=闭集；值=到分隔符/行尾的有界跨度）——页眉「主讲人：张三；
# 邮箱：x@y.z」压缩单行形态与独立行形态都覆盖。
_PII_KV_RE = re.compile(
    r"(?:主讲人|主讲|任课教师|授课教师|教师|联系人|邮箱|邮件|电子邮箱|电话|"
    r"联系电话|手机|微信|QQ|qq|Email|email|EMAIL|Tel|TEL|tel)\s*[:：]\s*"
    r"[^；;\n，,。]{0,60}"
)
# 页眉整行形态（行首即联系人键）——整行丢弃
_PII_HEADER_LINE_RE = re.compile(
    r"^\s*(?:主讲人|主讲|任课教师|授课教师|教师|联系人|邮箱|邮件|电子邮箱|电话|"
    r"联系电话|手机|微信|QQ|qq|Email|email|EMAIL|Tel|TEL|tel)\s*[:：]"
)

_PII_PATTERNS = (_PII_EMAIL_RE, _PII_MOBILE_RE, _PII_LANDLINE_RE)


def filter_contact_pii(text: Any) -> str:
    """闭集联系人 PII 洗除：键值对跨度→占位；整行页眉→丢行；裸邮箱/电话→占位。

    幂等（占位串自身不再命中任何模式）；非字符串入参原样转 str。
    """
    value = str(text or "")
    if not value:
        return ""
    # ①页眉整行丢弃（行粒度）
    lines = value.split("\n")
    kept = [ln for ln in lines if not _PII_HEADER_LINE_RE.match(ln)]
    out = "\n".join(kept)
    # ②联系人键值对跨度 → 占位（页眉压缩单行形态）
    out = _PII_KV_RE.sub(PII_REDACT, out)
    # ③裸邮箱/手机/座机 → 占位
    for pattern in _PII_PATTERNS:
        out = pattern.sub(PII_REDACT, out)
    return out


def has_contact_pii(text: Any) -> bool:
    """判别面（钉测用）：洗除前是否命中任一闭集模式。"""
    value = str(text or "")
    if not value:
        return False
    for ln in value.split("\n"):
        if _PII_HEADER_LINE_RE.match(ln):
            return True
    if _PII_KV_RE.search(value):
        return True
    return any(pattern.search(value) for pattern in _PII_PATTERNS)
