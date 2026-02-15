"""Tests voor extension integrity verificatie (Fase 2.2)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from cortexbot.extensions.registry import _sha256_file, verify_extension_integrity
from cortexbot.models.extensions import ExtensionIntegrity, ExtensionManifest


@pytest.fixture()
def ext_dir(tmp_path: Path) -> Path:
    """Maak een extension directory met testbestanden."""
    d = tmp_path / "test_ext"
    d.mkdir()
    (d / "__init__.py").write_text("# test extension")
    (d / "hooks.py").write_text("def my_hook(): pass")
    return d


def _hash_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestSha256File:
    def test_correct_hash(self, ext_dir: Path) -> None:
        init = ext_dir / "__init__.py"
        assert _sha256_file(init) == _hash_of(init)

    def test_different_content_different_hash(self, ext_dir: Path) -> None:
        init = ext_dir / "__init__.py"
        h1 = _sha256_file(init)
        init.write_text("# modified")
        h2 = _sha256_file(init)
        assert h1 != h2


class TestVerifyIntegrity:
    def test_valid_hashes(self, ext_dir: Path) -> None:
        manifest = ExtensionManifest(
            id="test_ext",
            name="Test",
            integrity=ExtensionIntegrity(files={
                "__init__.py": _hash_of(ext_dir / "__init__.py"),
                "hooks.py": _hash_of(ext_dir / "hooks.py"),
            }),
        )
        errors = verify_extension_integrity(ext_dir, manifest)
        assert errors == []

    def test_hash_mismatch(self, ext_dir: Path) -> None:
        manifest = ExtensionManifest(
            id="test_ext",
            name="Test",
            integrity=ExtensionIntegrity(files={
                "__init__.py": "deadbeef" * 8,
            }),
        )
        errors = verify_extension_integrity(ext_dir, manifest)
        assert len(errors) == 1
        assert "Hash mismatch" in errors[0]

    def test_missing_file(self, ext_dir: Path) -> None:
        manifest = ExtensionManifest(
            id="test_ext",
            name="Test",
            integrity=ExtensionIntegrity(files={
                "missing.py": "abc123" * 8,
            }),
        )
        errors = verify_extension_integrity(ext_dir, manifest)
        assert len(errors) == 1
        assert "ontbreekt" in errors[0]

    def test_empty_integrity_ok(self, ext_dir: Path) -> None:
        """Geen integrity sectie = geen check."""
        manifest = ExtensionManifest(id="test_ext", name="Test")
        errors = verify_extension_integrity(ext_dir, manifest)
        assert errors == []


class TestManifestIntegrityParsing:
    def test_parse_integrity_from_dict(self) -> None:
        data = {
            "id": "myext",
            "name": "My Ext",
            "integrity": {
                "files": {
                    "__init__.py": "abc123def456",
                    "hooks.py": "789012345678",
                }
            },
        }
        manifest = ExtensionManifest.from_dict(data)
        assert manifest.integrity.files["__init__.py"] == "abc123def456"
        assert manifest.integrity.files["hooks.py"] == "789012345678"

    def test_parse_without_integrity(self) -> None:
        data = {"id": "myext", "name": "My Ext"}
        manifest = ExtensionManifest.from_dict(data)
        assert manifest.integrity.files == {}
