"""RFC 6238 TOTP(时间型一次性口令)最小实现,纯标准库。

与 ``src/api/totp.py`` 同源(2026-12-02 复制):Worker 是独立发布单元
(GitHub Actions checkout 本仓),不能 import 客户端的 ``src`` 包,故在
worker 包内持有一份。两份实现必须保持一致(守卫测试钉哈希)。

用途:登录链二级认证(userAndOtp)——学校 id.fudan 在风控触发时要求
密码之后追加一道动态口令;密钥随加密任务信封(source_credentials.totp_secret)
或环境变量传入,活码只在内存中计算提交。

密钥值与算出的活码**零落盘、零日志、零回显**;密钥缺失时调用方按
「无 OTP 能力」诚实失败(与既有 platform_auth_failed 同码)。

算法参数与学校验证器 app 对齐:SHA1 / 6 位 / 30 秒窗。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import struct
import time

STEP_SECONDS = 30
DIGITS = 6
ALGO = "sha1"


def hotp(key: bytes, counter: int, digits: int = DIGITS, algo: str = ALGO) -> str:
    """RFC 4226 HOTP:counter -> digits 位码(十进制字符串,前导零保留)。"""
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, algo.replace("-", "_")).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits)


def decode_secret(secret_b32: str) -> bytes:
    """Base32 密钥 → 原始字节;容忍空格与缺失的 padding;非法输入抛 ValueError。"""
    raw = str(secret_b32 or "").strip().replace(" ", "").upper()
    if not raw:
        raise ValueError("empty totp secret")
    pad = "=" * ((8 - len(raw) % 8) % 8)
    return base64.b32decode(raw + pad)


def totp(secret_b32: str, at_time: float | None = None) -> str:
    """RFC 6238 TOTP:密钥(Base32)+ 时刻 → 当前 30 秒窗的 6 位码。"""
    key = decode_secret(secret_b32)
    moment = time.time() if at_time is None else float(at_time)
    counter = int(moment // STEP_SECONDS)
    return hotp(key, counter)


def seconds_into_window(at_time: float | None = None) -> float:
    """当前时刻在本 30 秒窗内已过的秒数(调用方据此执行窗尾余量纪律)。"""
    moment = time.time() if at_time is None else float(at_time)
    return moment % STEP_SECONDS
