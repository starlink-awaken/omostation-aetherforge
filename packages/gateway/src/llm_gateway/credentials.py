"""CredentialsManager — SQLite 凭据 + 配额 + 约束管理。

Magpie 是唯一的运行时配额来源。旧 cc-switch/CodexBar 名称仅保留为
无副作用的 API 兼容入口，不再扫描旧 CLI、读取旧数据库或执行旧命令。

替代环境变量管理 API Key，提供:
  - 凭据安全存储 (SQLite + 可选的加密)
  - 多 Key 轮转 (一个 Provider 多个 Key)
  - 月度预算约束
  - 配额查询与预警

用法::

    from llm_gateway.credentials import CredentialsManager

    cm = CredentialsManager()
    cm.add_key("openai", "sk-xxx")
    cm.add_key("openai", "sk-yyy", weight=30)  # 30% 流量

    key = cm.get_key("openai")  # 按权重返回
    print(cm.get_quota("openai"))  # 配额状态

CLI::

    aetherforge credentials add openai --key sk-xxx
    aetherforge credentials list
    aetherforge credentials quota openai
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .pricing import PricingRegistry

_log = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path.home() / ".aetherforge" / "credentials.db"


@contextmanager
def _get_connection(db_path: str | Path) -> Generator[sqlite3.Connection]:
    """Context manager: WAL + NORMAL + auto-commit/rollback. Per-call close."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()


@dataclass
class CredentialEntry:
    """A single API key / credential entry."""

    provider: str = ""
    api_key: str = ""
    base_url: str = ""
    weight: int = 100  # 流量权重 (用于多 Key 轮转)
    is_active: bool = True
    note: str = ""
    created_at: float = 0.0


@dataclass
class BudgetConstraint:
    """Monthly budget constraint for a provider."""

    provider: str = ""
    monthly_limit: float = 0.0  # 月预算上限 ($)
    action: str = "warn"  # block | warn | log
    current_month_spend: float = 0.0
    month: str = ""  # "YYYY-MM"


# ── CodexBar integration ──────────────────────────────────────────────────

def _find_codexbar() -> str | None:
    """Deprecated compatibility probe. Magpie replaced CodexBar."""
    return None


def codexbar_available() -> bool:
    """Compatibility status. CodexBar is never an active source."""
    return False


def fetch_codexbar_quota(provider: str) -> dict[str, Any]:
    """Compatibility wrapper that delegates to Magpie without old CLI access."""
    from .magpie_client import fetch_magpie_quota

    return fetch_magpie_quota(provider)


# ── Legacy compatibility names ─────────────────────────────────────────────


def _find_cc_switch_db() -> str | None:
    """Deprecated compatibility probe. Magpie replaced cc-switch storage."""
    return None


def import_from_cc_switch(db_path: str | None = None) -> int:
    """Deprecated no-op. The old database is never opened."""
    del db_path
    _log.warning("cc-switch import ignored: Magpie is the only runtime source")
    return 0


def _import_cc_switch_impl(db_path: str | None = None) -> int:
    """Private compatibility no-op kept to prevent legacy database access."""
    del db_path
    return 0


class CredentialsManager:
    """SQLite-backed credential and quota manager.

    Thread-safe. Replaces environment variable management for API keys.
    """

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
    ) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.RLock()
        self._pricing = PricingRegistry()
        self._init_db()
        self._migrate_env_vars()
        # Legacy cc-switch import is intentionally never invoked. Magpie is authoritative.

    def _init_db(self) -> None:
        """Initialize schema."""
        with _get_connection(self._db_path) as conn:
            c = conn.cursor()
            c.execute("""
                CREATE TABLE IF NOT EXISTS credentials (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    base_url TEXT DEFAULT '',
                    weight INTEGER DEFAULT 100,
                    is_active INTEGER DEFAULT 1,
                    note TEXT DEFAULT '',
                    created_at REAL NOT NULL
                )
            """)
            c.execute("""
                CREATE INDEX IF NOT EXISTS idx_cred_provider
                ON credentials(provider)
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS budgets (
                    provider TEXT PRIMARY KEY,
                    monthly_limit REAL NOT NULL DEFAULT 0.0,
                    action TEXT NOT NULL DEFAULT 'warn',
                    month TEXT NOT NULL DEFAULT '',
                    month_spend REAL NOT NULL DEFAULT 0.0
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    tokens_input INTEGER DEFAULT 0,
                    tokens_output INTEGER DEFAULT 0,
                    cost REAL NOT NULL DEFAULT 0.0,
                    timestamp REAL NOT NULL
                )
            """)

    def _migrate_env_vars(self) -> None:
        """Auto-import credentials from environment variables on first run."""
        with _get_connection(self._db_path) as conn:
            c = conn.cursor()
            existing = c.execute("SELECT COUNT(*) FROM credentials").fetchone()[0]
            if existing > 0:
                return

            env_map = {
                "openai": ("OPENAI_API_KEY", ""),
                "anthropic": ("ANTHROPIC_API_KEY", ""),
                "gemini": ("GOOGLE_API_KEY", ""),
                "deepseek": ("DEEPSEEK_API_KEY", ""),
                "azure": ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"),
            }
            now = time.time()
            for provider, (key_env, url_env) in env_map.items():
                api_key = os.environ.get(key_env, "")
                if api_key:
                    base_url = os.environ.get(url_env, "") if url_env else ""
                    c.execute(
                        """INSERT INTO credentials
                           (provider, api_key, base_url, weight, is_active, created_at)
                           VALUES (?, ?, ?, 100, 1, ?)""",
                        (provider, api_key, base_url, now),
                    )
                    _log.info("Migrated %s credential from env", provider)

    # ── Credential CRUD ──────────────────────────────────────────────────────

    def add_key(
        self,
        provider: str,
        api_key: str,
        base_url: str = "",
        weight: int = 100,
        note: str = "",
    ) -> None:
        """Add an API key for a provider.

        Idempotent on (provider, api_key): re-adding the same pair updates its
        metadata in place instead of inserting a duplicate row. Before the
        Magpie migration, the legacy cc-switch importer called this on every
        gateway start without de-duplication. That historical behavior had
        produced duplicate rows for one provider key and is no longer active.
        """
        with self._lock:
            with _get_connection(self._db_path) as conn:
                existing = conn.execute(
                    "SELECT id FROM credentials WHERE provider = ? AND api_key = ?",
                    (provider, api_key),
                ).fetchone()
                if existing is not None:
                    conn.execute(
                        "UPDATE credentials SET base_url = ?, weight = ?, note = ?, is_active = 1 WHERE id = ?",
                        (base_url, weight, note, existing[0]),
                    )
                    return
                conn.execute(
                    """INSERT INTO credentials
                       (provider, api_key, base_url, weight, is_active, note, created_at)
                       VALUES (?, ?, ?, ?, 1, ?, ?)""",
                    (provider, api_key, base_url, weight, note, time.time()),
                )

    def remove_key(self, provider: str, api_key: str) -> bool:
        """Remove a specific key."""
        with self._lock:
            with _get_connection(self._db_path) as conn:
                conn.execute("DELETE FROM credentials WHERE provider = ? AND api_key = ?", (provider, api_key))
                return conn.total_changes > 0

    def mark_key_active(self, provider: str, api_key: str, active: bool) -> bool:
        """标记某个 key 的存活状态(401 验证死/复验活)。

        get_key 只在 is_active=1 的行里选, 死 key 标 0 后自动出局。
        返回是否有行被更新。
        """
        with self._lock:
            with _get_connection(self._db_path) as conn:
                # 2026-08-24 真修复(PR #62 无效的根因): UPDATE 对"值已是
                # 目标值"的行也计入 total_changes, 已活 key 的复活路径每次
                # 都返回 True → 事件刷屏(当日 157 条)。只匹配反向行,
                # 让返回值 = 真实状态变更。
                target = 1 if active else 0
                cur = conn.execute(
                    "UPDATE credentials SET is_active = ? WHERE provider = ? AND api_key = ? AND is_active != ?",
                    (target, provider, api_key, target),
                )
                return cur.rowcount > 0

    def reverify_provider_keys(self, timeout: float = 8.0) -> dict[str, int]:
        """对所有多 key provider 逐 key 验证(GET base_url/models), 标活/死。

        判定保守: 仅 401/403 判死(明确凭据失效), 200 且清单非空判活,
        其余(404/超时/网络错)不动 —— 网关没实现 models 端点或暂时网络
        问题不该淘汰可能好的 key。单 key provider 的 key 死活由真实请求
        的 401 反馈处理(此处验也会因无对照而无收益)。
        返回 {provider: dead_count}。
        """
        import httpx

        dead: dict[str, int] = {}
        with _get_connection(self._db_path) as conn:
            # 2026-08-23: 从"仅多 key provider"扩展为全量 —— 单 key 过期(如
            # kimi)同样 401 判死; 死 key 出局后 get_key 返回 None, provider
            # is_available 转 False, discover 不再注册该引擎模型(见
            # SSOTProviderAdapter.discover 准入), scheduler 不再选中死模型。
            rows = conn.execute(
                "SELECT DISTINCT provider, api_key, base_url FROM credentials WHERE is_active = 1"
            ).fetchall()
        for provider, api_key, base_url in rows:
            if not base_url:
                continue
            url = f"{str(base_url).rstrip('/')}/models"
            try:
                resp = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
            except Exception as exc:
                _log.debug("credential probe failed (%s)", type(exc).__name__)
                continue
            # P2.1 非标失效嗅探: 部分网关凭据失效时不回 401 而是 200 +
            # body 塞错误(openrouter/部分聚合网关实测如此)。特征表白名单式
            # 保守匹配(宁漏勿杀), 命中即与 401 同路径判死。
            body_text = ""
            if resp.status_code == 200:
                try:
                    body_text = resp.text[:2000].lower()
                except Exception:
                    body_text = ""
            nonstandard_auth_failures = (
                "invalid api key",
                "invalid_api_key",
                "unauthorized",
                "authentication failed",
                "invalid token",
                "api key not valid",
            )
            if any(sig in body_text for sig in nonstandard_auth_failures) and '"data"' not in body_text and "model" not in body_text[:200]:
                if self.mark_key_active(str(provider), str(api_key), active=False):
                    dead[str(provider)] = dead.get(str(provider), 0) + 1
                    _log.warning("credential disabled: %s key nonstandard auth failure (200+body)", provider)
                    from .events import emit

                    emit("credential_evicted", {"provider": str(provider), "reason": "probe_200_body_auth_error"})
                continue
            if resp.status_code in (401, 403):
                if self.mark_key_active(str(provider), str(api_key), active=False):
                    dead[str(provider)] = dead.get(str(provider), 0) + 1
                    _log.warning("credential disabled: %s key failed auth (401/403)", provider)
                    from .events import emit

                    emit("credential_evicted", {"provider": str(provider), "reason": "probe_401_403"})
            elif resp.status_code == 200:
                # 曾被标死的 key 复验通过则复活(自动恢复)。mark 返回
                # "是否有行被更新" —— 仅真正从死变活时才发事件, 否则每轮
                # 复验都会对全部健康 key 刷屏(2026-08-24 日报实测暴露)。
                if self.mark_key_active(str(provider), str(api_key), active=True):
                    from .events import emit

                    emit("credential_revived", {"provider": str(provider)})
        return dead

    def health_snapshot(self) -> list[dict[str, object]]:
        """凭据健康视图(/stats 用): 每 provider 活/死 key 计数。"""
        with self._lock:
            with _get_connection(self._db_path) as conn:
                rows = conn.execute(
                    "SELECT provider, is_active, COUNT(*) AS n FROM credentials GROUP BY provider, is_active"
                ).fetchall()
        out: dict[str, dict[str, object]] = {}
        for provider, active, n in rows:
            entry = out.setdefault(str(provider), {"provider": str(provider), "active_keys": 0, "dead_keys": 0})
            if active:
                entry["active_keys"] = n
            else:
                entry["dead_keys"] = n
        return sorted(out.values(), key=lambda e: str(e["provider"]))

    def budget_snapshot(self) -> list[dict[str, object]]:
        """预算视图(/stats 用): limit/spend/action/是否已触发拦截。"""
        with self._lock:
            with _get_connection(self._db_path) as conn:
                rows = conn.execute(
                    "SELECT provider, monthly_limit, action, month_spend FROM budgets"
                ).fetchall()
        out = []
        for provider, limit, action, spend in rows:
            limit_f = float(limit or 0.0)
            out.append(
                {
                    "provider": str(provider),
                    "monthly_limit": limit_f,
                    "action": str(action or ""),
                    "month_spend": float(spend or 0.0),
                    "blocked": bool(limit_f) and float(spend or 0.0) >= limit_f and str(action) == "block",
                }
            )
        return out

    def budget_blocked(self, provider: str) -> bool:
        """该凭据名是否已超月预算且动作为 block(请求路径轻量查询, 不走 codexbar)。

        codexbar 遗产的"预算拦截"此前从未接线: budgets 表有配置(如
        deepseek 月限 $50/block)但无任何请求路径读取它 —— 超支无保护。
        """
        with self._lock:
            with _get_connection(self._db_path) as conn:
                row = conn.execute(
                    "SELECT monthly_limit, month_spend FROM budgets "
                    "WHERE provider = ? AND action = 'block'",
                    (provider,),
                ).fetchone()
        if not row:
            return False
        limit, spend = row
        return bool(limit) and (spend or 0.0) >= float(limit)

    def get_key(self, provider: str) -> str | None:
        """Get an API key for *provider*, with weighted random selection.

        Supports multi-key rotation: keys with higher ``weight`` are
        more likely to be returned.
        """
        with self._lock:
            with _get_connection(self._db_path) as conn:
                rows = conn.execute(
                    """SELECT * FROM credentials
                       WHERE provider = ? AND is_active = 1
                       ORDER BY weight DESC""",
                    (provider,),
                ).fetchall()

        if not rows:
            return None
        if len(rows) == 1:
            return rows[0]["api_key"]

        # Weighted random selection (non-cryptographic use OK)
        import random

        total_weight = sum(r["weight"] for r in rows)
        r = random.randint(0, total_weight - 1)  # noqa: S311 (weighted load balance)
        for row in rows:
            r -= row["weight"]
            if r < 0:
                return row["api_key"]
        return rows[-1]["api_key"]

    def list_keys(self, provider: str = "") -> list[dict[str, Any]]:
        """List all stored credentials."""
        with self._lock:
            with _get_connection(self._db_path) as conn:
                if provider:
                    rows = conn.execute("SELECT * FROM credentials WHERE provider = ?", (provider,)).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM credentials").fetchall()
        return [
            {
                "provider": r["provider"],
                "key_preview": r["api_key"][:8] + "..." if len(r["api_key"]) > 8 else "***",
                "weight": r["weight"],
                "active": bool(r["is_active"]),
                "note": r["note"] if r["note"] else "",
            }
            for r in rows
        ]

    # ── Budget / Quota ───────────────────────────────────────────────────────

    def set_budget(self, provider: str, monthly_limit: float, action: str = "warn") -> None:
        """Set monthly budget for a provider.

        Args:
            provider: Provider name.
            monthly_limit: Monthly spending limit in USD.
            action: What to do when exceeded — ``block``, ``warn``, or ``log``.
        """
        with self._lock:
            with _get_connection(self._db_path) as conn:
                current_month = datetime.now().strftime("%Y-%m")
                conn.execute(
                    """INSERT OR REPLACE INTO budgets
                       (provider, monthly_limit, action, month, month_spend)
                       VALUES (?, ?, ?, COALESCE(
                           (SELECT month FROM budgets WHERE provider = ?), ?), 0)""",
                    (provider, monthly_limit, action, provider, current_month),
                )

    def record_usage(
        self, provider: str, cost: float, model: str = "", tokens_input: int = 0, tokens_output: int = 0
    ) -> None:
        """Record a usage event and update budget tracking."""
        with self._lock:
            with _get_connection(self._db_path) as conn:
                # Usage log
                conn.execute(
                    """INSERT INTO usage_log
                       (provider, model, tokens_input, tokens_output, cost, timestamp)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (provider, model, tokens_input, tokens_output, cost, time.time()),
                )
                # Update monthly spend
                current_month = datetime.now().strftime("%Y-%m")
                conn.execute(
                    "UPDATE budgets SET month_spend = month_spend + ?, month = ? WHERE provider = ? AND month = ?",
                    (cost, current_month, provider, current_month),
                )

    def get_quota(self, provider: str, use_codexbar: bool = True) -> dict[str, Any]:
        """Get quota status for a provider.

        Tries the Magpie gateway first, then local budget tracking. The legacy
        ``use_codexbar`` argument is accepted for source compatibility only.

        Args:
            provider: Provider name.
            use_codexbar: Retained for API compatibility. Magpie is always tried first.

        Returns:
            Dict with ``provider``, ``limit``, ``used``, ``remaining``,
            ``usage_pct``, and ``source`` (``"magpie"`` or ``"local"``).
        """
        from .magpie_client import fetch_magpie_quota

        magpie_quota = fetch_magpie_quota(provider)
        if magpie_quota.get("status") == "available":
            used_pct = magpie_quota.get("used_pct")
            result = {
                "provider": provider,
                "source": "magpie",
                "status": "available",
                "limit": magpie_quota.get("limit"),
                "used": magpie_quota.get("used"),
                "remaining": magpie_quota.get("remaining"),
                "usage_pct": used_pct,
                "remaining_pct": magpie_quota.get("remaining_pct"),
                "reset_at": magpie_quota.get("reset_at"),
                "quota_known": bool(magpie_quota.get("quota_known")),
            }
            return result

        # Fallback to local budget tracking
        with self._lock:
            with _get_connection(self._db_path) as conn:
                current_month = datetime.now().strftime("%Y-%m")
                row = conn.execute(
                    "SELECT monthly_limit, action, month_spend FROM budgets WHERE provider = ?",
                    (provider,),
                ).fetchone()

        if not row:
            return {"provider": provider, "source": "local", "status": "unlimited"}

        limit, action, spend = row
        spend = spend or 0.0
        remaining = max(0.0, limit - spend)
        return {
            "provider": provider,
            "source": "local",
            "monthly_limit": limit,
            "spend": round(spend, 4),
            "remaining": round(remaining, 4),
            "usage_pct": round((spend / limit * 100) if limit > 0 else 0, 1),
            "action": action,
            "month": current_month,
        }

    def check_constraint(self, provider: str, estimated_cost: float = 0.0) -> dict[str, Any]:
        """Check if a request would violate budget constraints.

        Returns:
            Dict with ``allowed`` (bool), ``reason`` (str), and
            ``quota`` (dict).
        """
        quota = self.get_quota(provider)
        if quota.get("status") == "unlimited":
            return {"allowed": True, "reason": "unlimited", "quota": quota}

        would_exceed = (quota["spend"] + estimated_cost) > quota["monthly_limit"]

        if not would_exceed:
            return {"allowed": True, "reason": "within_budget", "quota": quota}

        action = quota.get("action", "warn")
        if action == "block":
            return {
                "allowed": False,
                "reason": f"Monthly budget ${quota['monthly_limit']:.2f} exceeded",
                "quota": quota,
            }
        elif action == "warn":
            return {"allowed": True, "reason": f"Warning: {quota['usage_pct']:.0f}% budget used", "quota": quota}
        else:
            return {"allowed": True, "reason": "budget_exceeded_logged", "quota": quota}

    # ── CLI-friendly ─────────────────────────────────────────────────────────

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of all credentials and quotas."""
        keys = self.list_keys()
        providers = list(set(k["provider"] for k in keys))

        quotas = {}
        for p in providers:
            q = self.get_quota(p)
            if q.get("status") != "unlimited":
                quotas[p] = q

        return {
            "total_keys": len(keys),
            "providers": providers,
            "keys": keys,
            "quotas": quotas,
        }
