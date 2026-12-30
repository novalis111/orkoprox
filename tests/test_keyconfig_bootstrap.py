# AUDITED-2026-12-29 (orkoprox-befund-buendel-1228-2): Tiefen-Audit, Datei vollstaendig gelesen.
"""Tests for keyconfig_bootstrap.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# scripts/ is not on the pythonpath — add manually
_SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def test_derive_tenant_id_app_prefix():
    from keyconfig_bootstrap import derive_tenant_id

    tenant, package = derive_tenant_id("app_tenant-b_abc123def456")
    assert tenant == "tenant-b"
    assert package == "app"


def test_derive_tenant_id_web_prefix():
    from keyconfig_bootstrap import derive_tenant_id

    tenant, package = derive_tenant_id("web_default_xyz789")
    assert tenant == "default"
    assert package == "web"


def test_derive_tenant_id_ci_prefix():
    from keyconfig_bootstrap import derive_tenant_id

    tenant, package = derive_tenant_id("ci_dev_111222333")
    assert tenant == "dev"
    assert package == "ci"


def test_derive_tenant_id_no_prefix_unknown():
    from keyconfig_bootstrap import derive_tenant_id

    tenant, package = derive_tenant_id("randomkey1234567")
    assert tenant == "unknown"
    assert package == "legacy"


def test_bootstrap_dry_run_no_redis():
    """--dry-run without a Redis connection."""
    from keyconfig_bootstrap import bootstrap

    result = bootstrap(
        ["app_tenant-a_aaa111", "app_tenant-b_bbb222"],
        redis_url="redis://no-redis-needed",
        daily_token_limit=1_000_000,
        dry_run=True,
    )
    assert len(result) == 2
    assert result["app_tenant-a_aaa111"]["tenant_id"] == "tenant-a"
    assert result["app_tenant-b_bbb222"]["tenant_id"] == "tenant-b"
    # dry run always sets already_existed=False (no lookup)
    assert result["app_tenant-a_aaa111"]["already_existed"] is False


def test_bootstrap_with_fakeredis():
    """With fakeredis as drop-in for a real Redis."""
    fakeredis = pytest.importorskip("fakeredis")
    from keyconfig_bootstrap import bootstrap
    from app.token_metering import TokenMeteringService

    fake = fakeredis.FakeRedis(decode_responses=True)

    # Erstes Mal: NEW

    # Patch the import path so the script's redis client uses fakeredis
    class _FakeRedisModule:
        Redis = type("R", (), {"from_url": staticmethod(lambda *a, **k: fake)})

    sys.modules["redis"] = _FakeRedisModule  # type: ignore[assignment]

    try:
        result1 = bootstrap(
            ["app_test_aaa111"],
            redis_url="redis://fake",
            daily_token_limit=2_000_000,
            dry_run=False,
        )
        assert result1["app_test_aaa111"]["already_existed"] is False
        # Second run: idempotent — already existed.
        # _config_cache lives in the service object, a new instance has a new cache
        # -> get_key_config reads from Redis and finds the entry
        svc = TokenMeteringService(fake)
        cfg = svc.get_key_config("app_test_aaa111")
        assert cfg is not None
        assert cfg.tenant_id == "test"
        assert cfg.daily_token_limit == 2_000_000
    finally:
        sys.modules.pop("redis", None)
