# AUDITED-2026-12-29 (orkoprox-befund-buendel-1228-2): Tiefen-Audit, Datei vollstaendig gelesen.
"""Tests for versioned startup quota sync, durable Redis persistence, and
warnings for unconfigured API keys.

Covers the three failure modes of unbounded live spend:
1. Keys configured in PROXY_API_KEYS without metering:config -> synced from
   versioned POLICY_FILE ([quota.default] and [quota.keys.*]) at startup/reload,
   enforcing 429 once exceeded without resetting usage counters.
2. Keys still lacking quota configuration -> loud, masked warnings at startup
   and (rate-limited) on requests.
3. Ephemeral Redis -> docker-compose.yml enables AOF + RDB on redis-data:/data,
   and startup persistence inspection warns loudly if a live Redis runs with
   appendonly=no and save="".
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.policy import Policy, PolicyLoader
from app.storage import MemoryStore, RedisStore
from app.token_metering import KeyConfig, TokenMeteringService


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    @property
    def messages(self) -> list[str]:
        return [r.getMessage() for r in self.records]


def _capture_metering_warnings() -> tuple[logging.Logger, _LogCapture, int]:
    log = logging.getLogger("app.token_metering")
    cap = _LogCapture()
    prev_level = log.level
    log.setLevel(logging.WARNING)
    log.addHandler(cap)
    return log, cap, prev_level


# ── 1. Policy TOML parsing for [quota.keys.*] and [quota.default] ──────────


class TestPolicyQuotaParsing:
    def test_parses_default_and_per_key_rules(self, tmp_path: Path) -> None:
        p = tmp_path / "orkoprox.toml"
        p.write_text(
            """
[quota.default]
daily_token_limit   = 1_000_000
monthly_token_limit = 20_000_000

[quota.keys.tenant-a]
package             = "business"
daily_token_limit   = 2_500_000
monthly_token_limit = 40_000_000
key_prefix          = "app_tenant-a_"

[quota.keys.ci-runner]
tenant_id           = "ci"
daily_token_limit   = 500_000
key_env             = "CI_GATEWAY_KEY"
active              = false
""",
            encoding="utf-8",
        )
        loader = PolicyLoader(str(p))
        assert loader.policy.quota_defaults == {
            "daily_token_limit": 1_000_000,
            "monthly_token_limit": 20_000_000,
        }
        assert set(loader.policy.quota_keys) == {"tenant-a", "ci-runner"}
        ta = loader.policy.quota_keys["tenant-a"]
        assert ta.tenant_id == "tenant-a"
        assert ta.package == "business"
        assert ta.daily_token_limit == 2_500_000
        assert ta.monthly_token_limit == 40_000_000
        assert ta.key_prefix == "app_tenant-a_"
        assert ta.active is True

        ci = loader.policy.quota_keys["ci-runner"]
        assert ci.tenant_id == "ci"
        assert ci.key_env == "CI_GATEWAY_KEY"
        assert ci.active is False

    def test_negative_quota_rejected_keeps_previous_policy(self, tmp_path: Path) -> None:
        p = tmp_path / "orkoprox.toml"
        p.write_text("[quota.default]\ndaily_token_limit = 1000\n", encoding="utf-8")
        loader = PolicyLoader(str(p))
        assert loader.policy.quota_defaults["daily_token_limit"] == 1000

        p.write_text("[quota.default]\ndaily_token_limit = -5\n", encoding="utf-8")
        assert loader.reload() is False
        assert loader.policy.quota_defaults["daily_token_limit"] == 1000


# ── 2. Startup / reload quota sync & enforcement ───────────────────────────


class TestSyncPolicyQuotas:
    def test_default_quota_seeds_all_static_keys_and_enforces_limit(self) -> None:
        svc = TokenMeteringService(store=MemoryStore())
        policy = Policy.from_dict(
            {
                "quota": {
                    "default": {
                        "daily_token_limit": 1000,
                        "monthly_token_limit": 5000,
                    }
                }
            }
        )
        key_a = "app_alpha_secretkeyvalue00000000000000000000"
        key_b = "plainunstructuredkey000000000000000000000000"

        summary = svc.sync_policy_quotas(policy, [key_a, key_b])
        assert summary == {"registered": 2, "updated": 0, "preserved": 0, "unconfigured": 0}

        cfg_a = svc.get_key_config(key_a)
        cfg_b = svc.get_key_config(key_b)
        assert cfg_a is not None and cfg_a.tenant_id == "alpha" and cfg_a.package == "app"
        assert cfg_a.daily_token_limit == 1000 and cfg_a.monthly_token_limit == 5000
        assert cfg_b is not None and cfg_b.tenant_id == "unknown" and cfg_b.package == "legacy"

        # Exceeding the synced limit blocks further requests (429 path).
        svc.record_usage(key_a, prompt_tokens=700, completion_tokens=400)
        allowed, cfg, _ = svc.check_budget(key_a)
        assert allowed is False
        assert cfg is not None

    def test_per_key_matching_precedence_and_no_plaintext_secret_in_toml(self) -> None:
        svc = TokenMeteringService(store=MemoryStore())
        key_env_val = "app_envtenant_111111111111111111111111111111"
        key_sha_val = "plain_shakey_2222222222222222222222222222222"
        key_pref_val = "acme_pref_3333333333333333333333333333333333"
        key_tenant_val = "web_gamma_4444444444444444444444444444444444"
        key_fallback = "raw_fallback_5555555555555555555555555555555"

        sha_hex = hashlib.sha256(key_sha_val.encode("utf-8")).hexdigest()
        policy = Policy.from_dict(
            {
                "quota": {
                    "default": {"daily_token_limit": 100_000, "monthly_token_limit": 1_000_000},
                    "keys": {
                        "from_env": {
                            "tenant_id": "env-tenant",
                            "key_env": "MY_SPECIAL_KEY",
                            "daily_token_limit": 111_000,
                            "monthly_token_limit": 1_110_000,
                        },
                        "from_sha": {
                            "tenant_id": "sha-tenant",
                            "key_sha256": sha_hex,
                            "daily_token_limit": 222_000,
                            "monthly_token_limit": 2_220_000,
                        },
                        "short_prefix": {
                            "tenant_id": "short",
                            "key_prefix": "acme_",
                            "daily_token_limit": 300_000,
                        },
                        "long_prefix": {
                            "tenant_id": "pref-tenant",
                            "key_prefix": "acme_pref_",
                            "daily_token_limit": 333_000,
                            "monthly_token_limit": 3_330_000,
                        },
                        "gamma": {
                            "package": "pro",
                            "daily_token_limit": 444_000,
                            "monthly_token_limit": 4_440_000,
                        },
                    },
                }
            }
        )

        svc.sync_policy_quotas(
            policy,
            [key_sha_val, key_pref_val, key_tenant_val, key_fallback],
            environ={"MY_SPECIAL_KEY": key_env_val},
        )

        # key_env registered even though it was only referenced by env var name
        c_env = svc.get_key_config(key_env_val)
        assert c_env is not None and c_env.tenant_id == "env-tenant"
        assert c_env.daily_token_limit == 111_000

        c_sha = svc.get_key_config(key_sha_val)
        assert c_sha is not None and c_sha.tenant_id == "sha-tenant"
        assert c_sha.daily_token_limit == 222_000

        # Longest prefix wins over shorter prefix
        c_pref = svc.get_key_config(key_pref_val)
        assert c_pref is not None and c_pref.tenant_id == "pref-tenant"
        assert c_pref.daily_token_limit == 333_000

        # Tenant-derived match from web_gamma_...
        c_gamma = svc.get_key_config(key_tenant_val)
        assert c_gamma is not None and c_gamma.tenant_id == "gamma" and c_gamma.package == "pro"
        assert c_gamma.daily_token_limit == 444_000

        # Fallback to [quota.default]
        c_fb = svc.get_key_config(key_fallback)
        assert c_fb is not None and c_fb.daily_token_limit == 100_000

    def test_sync_preserves_usage_counters_and_manual_admin_overrides(self) -> None:
        store = MemoryStore()
        svc = TokenMeteringService(store=store)
        key_default = "app_def_111111111111111111111111111111111111"
        key_manual = "app_man_222222222222222222222222222222222222"

        # Manual admin registration before policy sync
        svc.register_key(
            key_manual,
            KeyConfig(tenant_id="man", daily_token_limit=9_999_999, package="enterprise"),
        )
        # Existing accumulated usage before restart/sync
        svc.record_usage(key_default, prompt_tokens=400, completion_tokens=100)

        p1 = Policy.from_dict({"quota": {"default": {"daily_token_limit": 1000}}})
        s1 = svc.sync_policy_quotas(p1, [key_default, key_manual])
        assert s1["registered"] == 1
        assert s1["preserved"] == 1
        # Usage survived intact
        assert svc.get_daily_usage(key_default).total_tokens == 500
        # Manual override untouched by [quota.default]
        cfg_m = svc.get_key_config(key_manual)
        assert cfg_m is not None and cfg_m.daily_token_limit == 9_999_999

        # Policy default tightened on reload -> updates policy_default key, keeps manual key
        p2 = Policy.from_dict({"quota": {"default": {"daily_token_limit": 400}}})
        s2 = svc.sync_policy_quotas(p2, [key_default, key_manual])
        assert s2["updated"] == 1
        assert s2["preserved"] == 1
        cfg_d = svc.get_key_config(key_default)
        assert cfg_d is not None and cfg_d.daily_token_limit == 400
        # Existing 500 tokens now immediately exceeds the tightened 400 limit!
        allowed, _, _ = svc.check_budget(key_default)
        assert allowed is False


# ── 3. Warnings for keys without quota configuration ───────────────────────


class TestUnconfiguredKeyWarnings:
    def test_startup_warn_unconfigured_keys_masks_secret_and_detects_gaps(self) -> None:
        svc = TokenMeteringService(store=MemoryStore())
        key_missing = "sk_live_missing_supersecret_9999999999999999"
        key_unlimited = "sk_live_unlim_supersecret_888888888888888888"
        key_ok = "sk_live_ok_supersecret_777777777777777777777"

        svc.register_key(
            key_unlimited,
            KeyConfig(tenant_id="unlim", daily_token_limit=0, monthly_token_limit=0),
        )
        svc.register_key(
            key_ok,
            KeyConfig(tenant_id="ok", daily_token_limit=100_000),
        )

        log, cap, prev = _capture_metering_warnings()
        try:
            flagged = svc.warn_unconfigured_keys([key_missing, key_unlimited, key_ok])
        finally:
            log.removeHandler(cap)
            log.setLevel(prev)

        assert len(flagged) == 2
        joined = "\n".join(cap.messages)
        assert "no metering quota configured" in joined
        assert "unlimited metering quota" in joined
        # Raw secrets MUST NEVER appear in logs
        assert key_missing not in joined
        assert key_unlimited not in joined
        assert "ok_super" not in joined

    def test_check_budget_warns_rate_limited_for_unconfigured_key(self) -> None:
        svc = TokenMeteringService(store=MemoryStore(), unconfigured_warn_interval_s=300.0)
        raw_key = "sk_unconfigured_secret_value_1234567890123456"

        log, cap, prev = _capture_metering_warnings()
        try:
            allowed1, cfg1, _ = svc.check_budget(raw_key)
            allowed2, cfg2, _ = svc.check_budget(raw_key)
        finally:
            log.removeHandler(cap)
            log.setLevel(prev)

        assert allowed1 is True and cfg1 is None
        assert allowed2 is True and cfg2 is None
        # Logged once (rate-limited on the immediate second call) and never leaks raw key
        assert len(cap.messages) == 1
        assert "without metering quota" in cap.messages[0]
        assert raw_key not in cap.messages[0]


# ── 4. Durable Redis persistence (docker-compose.yml + runtime check) ──────


class TestRedisPersistence:
    def test_docker_compose_enables_redis_persistence(self) -> None:
        compose = (Path(__file__).resolve().parent.parent / "docker-compose.yml").read_text(
            encoding="utf-8"
        )
        # Must NOT disable both RDB and AOF persistence
        assert '"--appendonly", "no"' not in compose
        assert '"--save", ""' not in compose
        # Must enable durable AOF and RDB persistence onto redis-data:/data
        assert '"--appendonly", "yes"' in compose
        assert '"--save"' in compose
        assert "redis-data:/data" in compose

    def test_redis_store_detects_ephemeral_and_warns(self) -> None:
        fake_redis = MagicMock()
        fake_redis.config_get.side_effect = lambda param: (
            {"appendonly": "no"} if param == "appendonly" else {"save": ""}
        )
        svc = TokenMeteringService(store=RedisStore(fake_redis))

        log, cap, prev = _capture_metering_warnings()
        try:
            ok, mode = svc.check_store_persistence()
        finally:
            log.removeHandler(cap)
            log.setLevel(prev)

        assert ok is False
        assert mode == "redis_ephemeral"
        assert any("persistence disabled" in m for m in cap.messages)

    def test_redis_store_accepts_aof_or_rdb_as_persistent(self) -> None:
        for aof, save in [("yes", ""), ("no", "60 1"), ("yes", "60 1")]:
            fake_redis = MagicMock()
            fake_redis.config_get.side_effect = (
                lambda param, _aof=aof, _save=save: (
                    {"appendonly": _aof} if param == "appendonly" else {"save": _save}
                )
            )
            svc = TokenMeteringService(store=RedisStore(fake_redis))
            ok, mode = svc.check_store_persistence()
            assert ok is True
            assert mode == "redis_persistent"

    def test_redis_store_handles_restricted_config_get_gracefully(self) -> None:
        fake_redis = MagicMock()
        fake_redis.config_get.side_effect = PermissionError("CONFIG disabled")
        svc = TokenMeteringService(store=RedisStore(fake_redis))
        ok, mode = svc.check_store_persistence()
        assert ok is True
        assert mode == "redis_unknown"

    def test_memory_store_warns_in_production_mode(self) -> None:
        svc = TokenMeteringService(store=MemoryStore())
        log, cap, prev = _capture_metering_warnings()
        try:
            ok, mode = svc.check_store_persistence(warn_in_memory=True)
        finally:
            log.removeHandler(cap)
            log.setLevel(prev)

        assert ok is False
        assert mode == "in_memory"
        assert any("in-memory store" in m for m in cap.messages)


# ── 5. App-level wiring: monthly 429 message & startup sync helper ─────────


def test_budget_exceeded_message_distinguishes_daily_and_monthly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_mod

    svc = TokenMeteringService(store=MemoryStore())
    monkeypatch.setattr(main_mod, "metering_service", svc)

    key = "app_monthly_00000000000000000000000000000000"
    cfg = KeyConfig(tenant_id="monthly", daily_token_limit=0, monthly_token_limit=1000)
    svc.register_key(key, cfg)
    svc.record_usage(key, prompt_tokens=600, completion_tokens=500)

    allowed, got_cfg, usage = svc.check_budget(key)
    assert allowed is False
    msg = main_mod._budget_exceeded_message(key, got_cfg, usage)
    assert "Monthly token budget exceeded" in msg
    assert "1100/1000" in msg


def test_startup_sync_helper_syncs_policy_and_warns_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.main as main_mod
    from app.config import Settings

    policy_file = tmp_path / "orkoprox.toml"
    policy_file.write_text(
        """
[quota.keys.alpha]
daily_token_limit = 500
monthly_token_limit = 5000
""",
        encoding="utf-8",
    )
    key_alpha = "app_alpha_0000000000000000000000000000000000"
    key_unconf = "plain_unconf_0000000000000000000000000000000"

    svc = TokenMeteringService(store=MemoryStore())
    monkeypatch.setattr(main_mod, "metering_service", svc)
    monkeypatch.setattr(main_mod, "policy_loader", PolicyLoader(str(policy_file)))
    monkeypatch.setattr(
        main_mod,
        "settings",
        Settings(_env_file=None, proxy_api_keys=f"{key_alpha},{key_unconf}"),
    )

    log, cap, prev = _capture_metering_warnings()
    try:
        summary = main_mod._sync_policy_quotas_and_audit(check_persistence=False)
    finally:
        log.removeHandler(cap)
        log.setLevel(prev)

    assert summary["registered"] == 1
    assert summary["unconfigured"] == 1
    assert svc.get_key_config(key_alpha) is not None
    assert svc.get_key_config(key_unconf) is None
    assert any("no metering quota configured" in m for m in cap.messages)
