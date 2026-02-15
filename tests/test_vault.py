"""Tests voor de Vault extensie -- crypto, store, tools, hooks."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from cortexbot.extensions.context import ExtensionContext
from cortexbot.store.database import Database


# --- Crypto tests ---


class TestCrypto:
    def test_derive_key_deterministic(self):
        from data.extensions.vault.crypto import derive_key

        salt = b"test-salt-16byte"
        key1 = derive_key("mijn-passphrase", salt)
        key2 = derive_key("mijn-passphrase", salt)
        assert key1 == key2

    def test_derive_key_different_salt(self):
        from data.extensions.vault.crypto import derive_key

        key1 = derive_key("passphrase", b"salt-aaaaaaaaaaaaa")
        key2 = derive_key("passphrase", b"salt-bbbbbbbbbbbbb")
        assert key1 != key2

    def test_encrypt_decrypt_roundtrip(self):
        from data.extensions.vault.crypto import decrypt, encrypt, make_fernet

        fernet = make_fernet("test-passphrase", b"salt-1234567890ab")
        plaintext = "super-secret-api-key-12345"
        encrypted = encrypt(fernet, plaintext)
        assert encrypted != plaintext
        assert decrypt(fernet, encrypted) == plaintext

    def test_decrypt_wrong_key_fails(self):
        from cryptography.fernet import InvalidToken

        from data.extensions.vault.crypto import decrypt, encrypt, make_fernet

        salt = b"salt-1234567890ab"
        fernet1 = make_fernet("correct-passphrase", salt)
        fernet2 = make_fernet("wrong-passphrase", salt)
        encrypted = encrypt(fernet1, "geheim")
        with pytest.raises(InvalidToken):
            decrypt(fernet2, encrypted)

    def test_get_or_create_salt(self, tmp_path: Path):
        from data.extensions.vault.crypto import get_or_create_salt

        salt_path = tmp_path / "data" / ".vault_salt"
        salt1 = get_or_create_salt(salt_path)
        assert len(salt1) == 16
        assert salt_path.exists()
        # Tweede keer: zelfde salt
        salt2 = get_or_create_salt(salt_path)
        assert salt1 == salt2

    def test_canary_validation(self):
        from data.extensions.vault.crypto import (
            encrypt_canary,
            make_fernet,
            validate_canary,
        )

        salt = b"salt-canary-test"
        fernet = make_fernet("passphrase", salt)
        canary = encrypt_canary(fernet)
        assert validate_canary(fernet, canary) is True

        wrong_fernet = make_fernet("andere-passphrase", salt)
        assert validate_canary(wrong_fernet, canary) is False


# --- Store tests ---


@pytest.fixture
async def vault_db(tmp_path: Path):
    """Database voor vault tests."""
    db = Database(tmp_path / "vault_test.db")
    await db.connect()
    yield db
    await db.close()


@pytest.fixture
def vault_context(vault_db, tmp_path: Path):
    """ExtensionContext voor vault."""
    return ExtensionContext(
        extension_id="vault",
        config={},
        data_dir=tmp_path / "vault_data",
        _db=vault_db,
    )


@pytest.fixture
async def local_store(vault_context):
    """Geinitialiseerde LocalVaultStore."""
    from data.extensions.vault.crypto import make_fernet
    from data.extensions.vault.store import LocalVaultStore

    fernet = make_fernet("test-passphrase", b"test-salt-16byte")
    store = LocalVaultStore(vault_context, fernet)
    await store.initialize()
    return store


class TestLocalVaultStore:
    async def test_set_and_get(self, local_store):
        await local_store.set("github_token", "ghp_abc123", "api_keys")
        result = await local_store.get("github_token", "api_keys")
        assert result == "ghp_abc123"

    async def test_get_nonexistent(self, local_store):
        result = await local_store.get("does_not_exist")
        assert result is None

    async def test_update_existing(self, local_store):
        await local_store.set("key1", "value1")
        await local_store.set("key1", "value2")
        assert await local_store.get("key1") == "value2"

    async def test_delete(self, local_store):
        await local_store.set("to_delete", "secret")
        assert await local_store.delete("to_delete") is True
        assert await local_store.get("to_delete") is None

    async def test_delete_nonexistent(self, local_store):
        assert await local_store.delete("nope") is False

    async def test_list_keys(self, local_store):
        await local_store.set("key1", "v1", "cat_a")
        await local_store.set("key2", "v2", "cat_b")
        await local_store.set("key3", "v3", "cat_a")
        all_keys = await local_store.list_keys()
        assert len(all_keys) == 3
        cat_a = await local_store.list_keys("cat_a")
        assert len(cat_a) == 2

    async def test_exists(self, local_store):
        await local_store.set("exists_key", "val")
        assert await local_store.exists("exists_key") is True
        assert await local_store.exists("not_here") is False

    async def test_categories_are_isolated(self, local_store):
        await local_store.set("same_key", "val_a", "cat_a")
        await local_store.set("same_key", "val_b", "cat_b")
        assert await local_store.get("same_key", "cat_a") == "val_a"
        assert await local_store.get("same_key", "cat_b") == "val_b"


# --- Tools tests ---


class TestVaultTools:
    @pytest.fixture(autouse=True)
    async def _setup_backend(self, local_store):
        """Zet de module-level backend voor tools."""
        from data.extensions.vault import tools

        tools._backend = local_store
        yield
        tools._backend = None

    async def test_vault_set_and_get(self):
        from data.extensions.vault.tools import VaultGet, VaultSet

        setter = VaultSet()
        result = await setter.execute(key="my_token", value="secret123", category="api")
        assert "opgeslagen" in result

        getter = VaultGet()
        result = await getter.execute(key="my_token", category="api")
        assert result == "secret123"

    async def test_vault_get_missing(self):
        from data.extensions.vault.tools import VaultGet

        getter = VaultGet()
        result = await getter.execute(key="nope")
        assert "niet gevonden" in result

    async def test_vault_delete(self):
        from data.extensions.vault.tools import VaultDelete, VaultSet

        setter = VaultSet()
        await setter.execute(key="del_me", value="gone")
        deleter = VaultDelete()
        result = await deleter.execute(key="del_me")
        assert "verwijderd" in result

    async def test_vault_list(self):
        from data.extensions.vault.tools import VaultList, VaultSet

        setter = VaultSet()
        await setter.execute(key="k1", value="v1", category="test")
        await setter.execute(key="k2", value="v2", category="test")
        lister = VaultList()
        result = await lister.execute(category="test")
        assert "k1" in result
        assert "k2" in result

    async def test_vault_set_missing_params(self):
        from data.extensions.vault.tools import VaultSet

        setter = VaultSet()
        result = await setter.execute(key="", value="val")
        assert "Error" in result

    async def test_vault_set_sensitive_key_warning(self):
        from data.extensions.vault.tools import VaultSet

        setter = VaultSet()
        result = await setter.execute(key="sk-proj-abc123456789", value="val")
        assert "Waarschuwing" in result

    async def test_vault_no_backend(self):
        from data.extensions.vault import tools
        from data.extensions.vault.tools import VaultGet

        tools._backend = None
        getter = VaultGet()
        result = await getter.execute(key="test")
        assert "niet geinitialiseerd" in result

    async def test_schemas(self):
        from data.extensions.vault.tools import VaultDelete, VaultGet, VaultList, VaultSet

        for tool_cls in [VaultGet, VaultSet, VaultDelete, VaultList]:
            tool = tool_cls()
            schema = tool.parameters_schema()
            assert schema["type"] == "object"
            assert "properties" in schema


# --- Hooks tests ---


class TestVaultHooks:
    async def test_audit_ignores_non_vault_tools(self):
        from data.extensions.vault.hooks import audit_vault_access

        result = await audit_vault_access(tool_name="shell_exec", arguments={"cmd": "ls"})
        assert result.modified is False

    async def test_audit_logs_vault_tools(self, vault_context):
        from data.extensions.vault import hooks
        from data.extensions.vault.hooks import audit_vault_access

        hooks._context = vault_context
        result = await audit_vault_access(
            tool_name="ext_vault_vault_set",
            arguments={"key": "test_key", "category": "api"},
        )
        assert result.modified is False  # Audit hook wijzigt data niet

        # Controleer dat er iets in de audit_log staat
        rows = await vault_context.query_db("audit_log", where="event_type LIKE 'vault.%'")
        assert len(rows) >= 1
        hooks._context = None

    async def test_redact_secrets(self, local_store):
        from data.extensions.vault import hooks
        from data.extensions.vault.hooks import redact_vault_secrets

        hooks._backend = local_store
        hooks._cache_timestamp = 0.0  # Forceer cache refresh

        await local_store.set("api_key", "super-secret-value-12345")

        result = await redact_vault_secrets(
            data="De API key is super-secret-value-12345, gebruik hem goed."
        )
        assert result.modified is True
        assert "[VAULT:REDACTED]" in result.data
        assert "super-secret-value-12345" not in result.data

        hooks._backend = None

    async def test_redact_no_secrets(self):
        from data.extensions.vault import hooks
        from data.extensions.vault.hooks import redact_vault_secrets

        hooks._backend = None
        hooks._cache_timestamp = 0.0

        result = await redact_vault_secrets(data="Gewone tekst zonder secrets")
        assert result.modified is False

    async def test_redact_skips_short_values(self, local_store):
        from data.extensions.vault import hooks
        from data.extensions.vault.hooks import redact_vault_secrets

        hooks._backend = local_store
        hooks._cache_timestamp = 0.0

        await local_store.set("pin", "1234")  # Te kort, wordt niet geredacteerd
        result = await redact_vault_secrets(data="Mijn pin is 1234")
        # Korte waarden (<8 chars) worden overgeslagen om false positives te voorkomen
        assert result.modified is False


# --- ExtensionContext tests ---


class TestExtensionContextNewMethods:
    async def test_delete_db_requires_where(self, vault_context):
        with pytest.raises(ValueError, match="WHERE clause is verplicht"):
            await vault_context.delete_db("ext_vault_secrets", where="")

    async def test_delete_db_validates_table(self, vault_context):
        with pytest.raises(PermissionError, match="mag niet schrijven"):
            await vault_context.delete_db("users", where="id = ?", params=(1,))

    async def test_execute_db_blocks_multiple_statements(self, vault_context):
        with pytest.raises(PermissionError, match="Meerdere SQL statements"):
            await vault_context.execute_db("DROP TABLE x; DROP TABLE y")

    async def test_execute_db_validates_table(self, vault_context):
        with pytest.raises(PermissionError):
            await vault_context.execute_db("DELETE FROM users WHERE id = 1")


# --- Key sensitivity tests ---


class TestKeySensitivity:
    def test_openai_key_detected(self):
        from data.extensions.vault.tools import _key_looks_sensitive

        assert _key_looks_sensitive("sk-proj-abc123456789") is not None

    def test_github_pat_detected(self):
        from data.extensions.vault.tools import _key_looks_sensitive

        assert _key_looks_sensitive("ghp_" + "a" * 36) is not None

    def test_normal_key_passes(self):
        from data.extensions.vault.tools import _key_looks_sensitive

        assert _key_looks_sensitive("github_token") is None
        assert _key_looks_sensitive("my_api_key") is None

    def test_aws_key_detected(self):
        from data.extensions.vault.tools import _key_looks_sensitive

        assert _key_looks_sensitive("AKIAIOSFODNN7EXAMPLE") is not None
