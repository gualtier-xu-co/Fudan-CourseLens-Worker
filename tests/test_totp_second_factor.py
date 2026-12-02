"""二级认证(userAndOtp)Worker 侧测试(AUTH-2FA,2026-12-02)。

覆盖:RFC 6238 向量(worker 包内 totp 模块)、两份 totp 实现同源守卫、
_resolve_second_factor 提交形状钉死(authPara={loginName, otpCode},无
password;requestNumber/authChainCode 取首响)、显式失败路径全部落既有
闭集码 platform_auth_failed、加密信封与环境变量两条密钥注入通道。

零真实端点:全部 mock。密钥纪律:测试只合成密钥(RFC 附录 B 测试密钥),
真实密钥零出现。
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

from courselens_worker import platform_session as ps
from courselens_worker import totp as totp_mod
from courselens_worker.platform_session import PlatformSession, PlatformSessionError

# RFC 6238 附录 B(SHA1)密钥 = base32("12345678901234567890")
RFC_SECRET_B32 = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
RFC_VECTORS_6DIGIT = [
    (59, "287082"),
    (1111111111, "050471"),
    (1234567890, "005924"),
    (2000000000, "279037"),
    (20000000000, "353130"),
]

SECOND_RESPONSE = {
    "code": "200",
    "message": "成功",
    "userName": "demo_user",
    "requestNumber": "req-1234567890abcdef1234567890abcdef",
    "loginToken": None,
    "moduleCodes": ["qr", "userAndMail", "userAndSms", "userAndOtp"],
    "authChainCode": "chain-from-first-response",
    "pageLevelNo": 1,
    "second": True,
}

OTP_OK_RESPONSE = {"code": "200", "message": "ok", "loginToken": "token-after-otp"}


def _session_with_secret(secret_b32: str) -> PlatformSession:
    session = PlatformSession.__new__(PlatformSession)
    session._otp_secret = secret_b32
    return session


def _run_second_factor(secret_b32, responses, frozen_time=1_700_000_000.0):
    session = _session_with_secret(secret_b32)
    submitted = []

    def fake_submit(payload):
        submitted.append(payload)
        return responses[min(len(submitted) - 1, len(responses) - 1)]

    with patch.object(totp_mod.time, "time", lambda: frozen_time), patch(
        "courselens_worker.platform_session.time.sleep", lambda _s: None
    ):
        token = session._resolve_second_factor(
            SECOND_RESPONSE,
            submit=fake_submit,
            lck="lck-original",
            entity_id="https://webvpn.fudan.edu.cn",
            request_type="chain_type",
        )
    return token, submitted


class Rfc6238VectorTests(unittest.TestCase):
    def test_appendix_b_vectors(self):
        for moment, want in RFC_VECTORS_6DIGIT:
            self.assertEqual(totp_mod.totp(RFC_SECRET_B32, at_time=moment), want)

    def test_totp_implementations_share_source(self):
        """同源守卫:worker 包与客户端 src 的四个函数逐字一致。

        发布面禁 import 私有模块(export 门),故按文件文本比对,不 import;
        客户端树不在(执行仓 CI)时跳过——守卫本质是开发树防线。
        """
        import ast as ast_module
        import sys as _sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[2]
        client_path = repo_root / "src" / "api" / "totp.py"
        if not client_path.exists():
            self.skipTest("client tree not present in this checkout layout")
        if str(repo_root) not in _sys.path:
            _sys.path.insert(0, str(repo_root))

        def function_sources(path, names):
            tree = ast_module.parse(path.read_text(encoding="utf-8"))
            found = {}
            for node in ast_module.walk(tree):
                if isinstance(node, (ast_module.FunctionDef, ast_module.AsyncFunctionDef)):
                    if node.name in names:
                        found[node.name] = ast_module.get_source_segment(
                            path.read_text(encoding="utf-8"), node
                        )
            return found

        names = {"hotp", "decode_secret", "totp", "seconds_into_window"}
        worker_src = function_sources(
            Path(totp_mod.__file__).resolve(), names
        )
        client_src = function_sources(client_path, names)
        self.assertEqual(sorted(worker_src), sorted(names))
        self.assertEqual(sorted(client_src), sorted(names))
        for fn in sorted(names):
            self.assertEqual(
                worker_src[fn],
                client_src[fn],
                f"totp.{fn} drifted between worker and client copies",
            )


class SecondFactorSubmitShapeTests(unittest.TestCase):
    def test_otp_accepted_returns_login_token(self):
        token, submitted = _run_second_factor(
            RFC_SECRET_B32, [OTP_OK_RESPONSE, OTP_OK_RESPONSE]
        )
        self.assertEqual(token, "token-after-otp")
        self.assertEqual(len(submitted), 1)
        payload = submitted[0]
        self.assertEqual(payload["authModuleCode"], "userAndOtp")
        self.assertEqual(payload["authChainCode"], "chain-from-first-response")
        self.assertEqual(payload["requestNumber"], SECOND_RESPONSE["requestNumber"])
        self.assertEqual(payload["lck"], "lck-original")
        self.assertEqual(payload["requestType"], "chain_type")
        self.assertEqual(payload["entityId"], "https://webvpn.fudan.edu.cn")
        para = payload["authPara"]
        self.assertEqual(para["loginName"], "demo_user")
        self.assertEqual(set(para.keys()), {"loginName", "otpCode"})
        self.assertTrue(para["otpCode"].isdigit() and len(para["otpCode"]) == 6)
        self.assertNotIn("password", payload)

    def test_rejected_then_next_window_accepted(self):
        rejected = {"code": "4020", "message": "You have 4 chances"}
        token, submitted = _run_second_factor(
            RFC_SECRET_B32, [rejected, OTP_OK_RESPONSE, OTP_OK_RESPONSE]
        )
        self.assertEqual(token, "token-after-otp")
        self.assertEqual(len(submitted), 2)


class SecondFactorExplicitFailureTests(unittest.TestCase):
    def _assert_fails_closed(self, secret_b32, responses):
        session = _session_with_secret(secret_b32)
        with patch.object(totp_mod.time, "time", lambda: 1_700_000_000.0), patch(
            "courselens_worker.platform_session.time.sleep", lambda _s: None
        ):
            with self.assertRaises(PlatformSessionError) as ctx:
                session._resolve_second_factor(
                    dict(SECOND_RESPONSE),
                    submit=lambda payload: responses[min(0, len(responses) - 1)],
                    lck="lck",
                    entity_id="https://webvpn.fudan.edu.cn",
                    request_type="chain_type",
                )
        self.assertEqual(str(ctx.exception), "platform_auth_failed")

    def test_no_otp_way_fails_closed(self):
        response = dict(SECOND_RESPONSE, moduleCodes=["qr", "userAndSms"])
        self._assert_fails_closed(RFC_SECRET_B32, [response])

    def test_missing_secret_fails_closed(self):
        self._assert_fails_closed("", [OTP_OK_RESPONSE])

    def test_rejected_twice_fails_closed(self):
        rejected = {"code": "4020", "message": "no"}
        self._assert_fails_closed(RFC_SECRET_B32, [rejected])


class CredentialInjectionTests(unittest.TestCase):
    def _stub_job(self, totp_secret):
        credentials = {"account": "student", "password": "pw"}
        if totp_secret is not None:
            credentials["totp_secret"] = totp_secret
        return {
            "payload": {"source_session": {"course_id": "c", "sub_id": "s"}},
            "secrets": {"source_credentials": credentials},
        }

    def test_materialize_injects_envelope_secret(self):
        captured = {}
        connector = Mock()
        connector.login = Mock(
            side_effect=lambda account, password: captured.update(
                {"account": account, "secret": connector._otp_secret}
            )
        )
        connector.close = Mock()
        with patch.object(
            ps, "PlatformSession", Mock(return_value=connector)
        ):
            ps.materialize_job_sources(self._stub_job(RFC_SECRET_B32))
        self.assertEqual(captured["secret"], RFC_SECRET_B32)

    def test_materialize_without_secret_stays_empty(self):
        captured = {}
        connector = Mock()
        connector.login = Mock(
            side_effect=lambda account, password: captured.update(
                {"secret": connector._otp_secret}
            )
        )
        connector.close = Mock()
        with patch.object(
            ps, "PlatformSession", Mock(return_value=connector)
        ):
            ps.materialize_job_sources(self._stub_job(None))
        self.assertEqual(captured["secret"], "")

    def test_cloud_environment_secret_is_popped_and_injected(self):
        connector = Mock()
        connector.login = Mock(return_value=None)
        env = {
            "COURSELENS_CLOUD_STUDENT_ID": "student",
            "COURSELENS_CLOUD_PASSWORD": "pw",
            ps.CLOUD_TOTP_SECRET_ENV: RFC_SECRET_B32,
        }
        with patch.object(ps, "PlatformSession", Mock(return_value=connector)), patch.dict(
            os.environ, env
        ):
            ps.cloud_session_from_environment()
        self.assertEqual(connector._otp_secret, RFC_SECRET_B32)
        self.assertNotIn(ps.CLOUD_TOTP_SECRET_ENV, os.environ)


if __name__ == "__main__":
    unittest.main()
