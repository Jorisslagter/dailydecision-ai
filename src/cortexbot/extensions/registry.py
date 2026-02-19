"""ExtensionRegistry -- laad, beheer en reload extensions."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from cortexbot.brain.hooks import HookPoint, HookRegistry
from cortexbot.extensions.base import Extension
from cortexbot.extensions.context import ExtensionContext
from cortexbot.models.extensions import ExtensionManifest
from cortexbot.models.skills import Skill
from cortexbot.tools.base import Tool
from cortexbot.tools.registry import ToolRegistry

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cortexbot.brain.skills import SkillRegistry


@dataclass
class StartupError:
    """Fout die optrad tijdens het laden van een extension bij startup."""

    extension_id: str
    error: str
    ext_dir: Path
    manifest_path: Path


def _sha256_file(path: Path) -> str:
    """Bereken SHA256 hash van een bestand."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def verify_extension_integrity(ext_dir: Path, manifest: ExtensionManifest) -> list[str]:
    """Verifieer SHA256 hashes van extension bestanden.

    Retourneert lijst van foutmeldingen (leeg = alles OK).
    """
    errors: list[str] = []
    for filename, expected_hash in manifest.integrity.files.items():
        file_path = ext_dir / filename
        if not file_path.exists():
            errors.append(f"Bestand ontbreekt: {filename}")
            continue
        actual = _sha256_file(file_path)
        if actual != expected_hash:
            errors.append(
                f"Hash mismatch: {filename} "
                f"(verwacht {expected_hash[:16]}..., "
                f"gevonden {actual[:16]}...)"
            )
    return errors


class ExtensionRegistry:
    """Laadt extensions uit een directory en registreert hun hooks en tools."""

    def __init__(
        self,
        extensions_dir: Path,
        hook_registry: HookRegistry,
        tool_registry: ToolRegistry,
        db: Any = None,
        bus: Any = None,
        settings: Any = None,
        require_integrity: bool = False,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self._extensions_dir = Path(extensions_dir)
        self._hook_registry = hook_registry
        self._tool_registry = tool_registry
        self._db = db
        self._bus = bus
        self._settings = settings
        self._require_integrity = require_integrity
        self._skill_registry = skill_registry

        self._manifests: dict[str, ExtensionManifest] = {}
        self._instances: dict[str, Extension] = {}
        self.startup_errors: list[StartupError] = []

    async def load_all(self) -> int:
        """Laad alle enabled extensions uit de extensions directory. Retourneert aantal."""
        if not self._extensions_dir.exists():
            return 0

        count = 0
        for ext_dir in sorted(self._extensions_dir.iterdir()):
            if not ext_dir.is_dir():
                continue
            manifest_path = ext_dir / "extension.yaml"
            if not manifest_path.exists():
                continue

            try:
                loaded = await self._load_extension(ext_dir, manifest_path)
                if loaded:
                    count += 1
            except Exception as e:
                logger.error("Extension '{}' laden mislukt: {}", ext_dir.name, e)
                self.startup_errors.append(StartupError(
                    extension_id=ext_dir.name,
                    error=str(e),
                    ext_dir=ext_dir,
                    manifest_path=manifest_path,
                ))

        return count

    async def reload(self, extension_id: str) -> None:
        """Hot-reload een extension: teardown + re-import + setup."""
        if extension_id not in self._manifests:
            raise ValueError(f"Extension '{extension_id}' niet geladen")

        ext_dir = self._extensions_dir / extension_id

        # Teardown bestaande instance
        await self.unload(extension_id)

        # Re-load
        manifest_path = ext_dir / "extension.yaml"
        if manifest_path.exists():
            await self._load_extension(ext_dir, manifest_path)
            logger.info("Extension '{}' herladen", extension_id)

    async def unload(self, extension_id: str) -> None:
        """Unload een extension: teardown + unregister hooks/tools."""
        instance = self._instances.pop(extension_id, None)
        if instance:
            try:
                await instance.teardown()
            except Exception as e:
                logger.error("Extension '{}' teardown fout: {}", extension_id, e)

        # Verwijder alle hooks van deze extension
        self._hook_registry.unregister_by_extension(extension_id)

        # Verwijder skills van deze extension
        if self._skill_registry:
            self._skill_registry.unregister_by_source(extension_id)

        # Verwijder tools met ext_ prefix
        # (ToolRegistry heeft geen unregister, dus we skippen dit voor nu)

        self._manifests.pop(extension_id, None)

    async def retry_failed(self, extension_id: str) -> bool:
        """Probeer een eerder mislukte extension opnieuw te laden. Retourneert True bij succes."""
        match = next((e for e in self.startup_errors if e.extension_id == extension_id), None)
        if not match:
            return False
        try:
            loaded = await self._load_extension(match.ext_dir, match.manifest_path)
            if loaded:
                self.startup_errors = [e for e in self.startup_errors if e.extension_id != extension_id]
                logger.info("Extension '{}' alsnog geladen na startup fout", extension_id)
                return True
        except Exception as e:
            logger.error("Extension '{}' retry mislukt: {}", extension_id, e)
        return False

    def list_extensions(self) -> list[ExtensionManifest]:
        """Lijst alle geladen extensions."""
        return list(self._manifests.values())

    async def _load_extension(self, ext_dir: Path, manifest_path: Path) -> bool:
        """Laad een enkele extension uit een directory. Retourneert True als geladen."""
        # 1. Parse manifest
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        manifest = ExtensionManifest.from_dict(raw)

        if not manifest.enabled:
            logger.debug("Extension '{}' is uitgeschakeld, overgeslagen", manifest.id)
            return False

        # 1b. Integrity verificatie
        if manifest.integrity.files:
            errors = verify_extension_integrity(ext_dir, manifest)
            if errors:
                for err in errors:
                    logger.error("Extension '{}' integrity: {}", manifest.id, err)
                if self._require_integrity:
                    logger.error("Extension '{}' geskipt (integrity verificatie mislukt)", manifest.id)
                    return False
                logger.warning(
                    "Extension '{}' geladen ondanks integrity fouten "
                    "(require_integrity=False)",
                    manifest.id,
                )
        elif self._require_integrity:
            logger.warning(
                "Extension '{}' heeft geen integrity hashes -- geskipt",
                manifest.id,
            )
            return False

        # 2. Valideer requires
        for setting_key in manifest.requires.settings:
            if not hasattr(self._settings, setting_key):
                logger.warning(
                    "Extension '{}' vereist setting '{}' die niet bestaat",
                    manifest.id,
                    setting_key,
                )

        # 3. Bouw context
        data_dir = ext_dir / "data"
        data_dir.mkdir(exist_ok=True)

        context = ExtensionContext(
            extension_id=manifest.id,
            config=manifest.config,
            data_dir=data_dir,
            _db=self._db,
            _bus=self._bus,
            _settings=self._settings,
        )

        # 4. Import en instantieer Extension class (als __init__.py bestaat)
        instance: Extension | None = None
        init_path = ext_dir / "__init__.py"
        if init_path.exists():
            module = self._import_module(manifest.id, init_path)
            # Zoek Extension subclass in module
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, Extension)
                    and attr is not Extension
                ):
                    instance = attr(context)
                    await instance.setup()
                    break

        # 5. Registreer hooks
        for hook_provide in manifest.provides.hooks:
            try:
                point = HookPoint(hook_provide.point)
            except ValueError:
                logger.error(
                    "Extension '{}': onbekend hook point '{}'",
                    manifest.id,
                    hook_provide.point,
                )
                continue

            # Import hook functie
            parts = hook_provide.function.rsplit(".", 1)
            if len(parts) != 2:
                logger.error(
                    "Extension '{}': ongeldige hook function '{}'",
                    manifest.id,
                    hook_provide.function,
                )
                continue

            module_name, func_name = parts
            module_path = ext_dir / f"{module_name}.py"
            if not module_path.exists():
                logger.error(
                    "Extension '{}': module '{}' niet gevonden",
                    manifest.id,
                    module_path,
                )
                continue

            mod = self._import_module(f"{manifest.id}.{module_name}", module_path)
            callback = getattr(mod, func_name, None)
            if not callback or not callable(callback):
                logger.error(
                    "Extension '{}': functie '{}' niet gevonden in '{}'",
                    manifest.id,
                    func_name,
                    module_path,
                )
                continue

            hook_name = f"ext_{manifest.id}_{func_name}"
            self._hook_registry.register(
                point=point,
                callback=callback,
                name=hook_name,
                priority=hook_provide.priority,
                extension_id=manifest.id,
            )

        # 6. Registreer tools
        for tool_provide in manifest.provides.tools:
            parts = tool_provide.function.rsplit(".", 1)
            if len(parts) != 2:
                continue

            module_name, class_name = parts
            module_path = ext_dir / f"{module_name}.py"
            if not module_path.exists():
                continue

            mod = self._import_module(f"{manifest.id}.{module_name}", module_path)
            tool_class = getattr(mod, class_name, None)
            if not tool_class or not (isinstance(tool_class, type) and issubclass(tool_class, Tool)):
                logger.error(
                    "Extension '{}': '{}' is geen Tool subclass",
                    manifest.id,
                    class_name,
                )
                continue

            tool_instance = tool_class()
            # Prefix tool name
            original_name = tool_provide.name or tool_instance.name
            tool_instance.name = f"ext_{manifest.id}_{original_name}"
            self._tool_registry.register(tool_instance)

        # 7. Registreer skills
        skills_loaded = 0
        if self._skill_registry and manifest.provides.skills:
            for skill_file in manifest.provides.skills:
                skill_path = ext_dir / skill_file
                if not skill_path.exists():
                    logger.error(
                        "Extension '{}': skill bestand '{}' niet gevonden",
                        manifest.id,
                        skill_file,
                    )
                    continue
                try:
                    data = yaml.safe_load(skill_path.read_text(encoding="utf-8"))
                    if data and isinstance(data, dict):
                        skill = Skill.from_dict(data)
                        self._skill_registry.register(skill, source=manifest.id)
                        skills_loaded += 1
                except Exception as e:
                    logger.warning(
                        "Extension '{}': skill '{}' laden mislukt: {}",
                        manifest.id,
                        skill_file,
                        e,
                    )

        self._manifests[manifest.id] = manifest
        if instance:
            self._instances[manifest.id] = instance

        parts = []
        if manifest.provides.hooks:
            parts.append(f"{len(manifest.provides.hooks)} hooks")
        if manifest.provides.tools:
            parts.append(f"{len(manifest.provides.tools)} tools")
        if skills_loaded:
            parts.append(f"{skills_loaded} skills")
        summary = ", ".join(parts) if parts else "geen providers"

        logger.info(
            "Extension '{}' v{} geladen ({})",
            manifest.id,
            manifest.version,
            summary,
        )
        return True

    @staticmethod
    def _import_module(name: str, path: Path) -> Any:
        """Importeer een Python module van een pad."""
        module_key = f"cortexbot_ext_{name}"
        # Verwijder eerdere versie uit cache (voor hot-reload)
        sys.modules.pop(module_key, None)

        spec = importlib.util.spec_from_file_location(module_key, path)
        if not spec or not spec.loader:
            raise ImportError(f"Kan module niet laden: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_key] = module
        spec.loader.exec_module(module)
        return module
