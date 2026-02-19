"""Extension manifest en gerelateerde modellen."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HookProvide:
    """Een hook die een extension aanbiedt."""

    point: str  # HookPoint value, bijv. "post_tool_call"
    function: str  # module.functie pad, bijv. "hooks.log_call"
    priority: int = 50


@dataclass
class ToolProvide:
    """Een tool die een extension aanbiedt."""

    function: str  # module.class pad, bijv. "tools.MyTool"
    name: str = ""  # override tool name (default: class name)


@dataclass
class ExtensionProvides:
    """Wat een extension aanbiedt aan de pipeline."""

    hooks: list[HookProvide] = field(default_factory=list)
    tools: list[ToolProvide] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)  # YAML bestandsnamen in ext dir


@dataclass
class ExtensionRequires:
    """Wat een extension nodig heeft."""

    permissions: list[str] = field(default_factory=list)  # bijv. ["read", "write"]
    settings: list[str] = field(default_factory=list)  # vereiste config keys


@dataclass
class ExtensionIntegrity:
    """Hash verificatie voor extension bestanden."""

    # file_naam -> SHA256 hex hash
    files: dict[str, str] = field(default_factory=dict)


@dataclass
class ExtensionManifest:
    """Manifest van een extension, geladen uit extension.yaml."""

    id: str
    name: str
    version: str = "1.0.0"
    description: str = ""
    enabled: bool = True
    provides: ExtensionProvides = field(default_factory=ExtensionProvides)
    requires: ExtensionRequires = field(default_factory=ExtensionRequires)
    config: dict[str, Any] = field(default_factory=dict)
    integrity: ExtensionIntegrity = field(default_factory=ExtensionIntegrity)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExtensionManifest:
        """Parse een manifest uit een dictionary (YAML/JSON)."""
        provides_data = data.get("provides", {})
        provides = ExtensionProvides(
            hooks=[
                HookProvide(
                    point=h["point"],
                    function=h["function"],
                    priority=h.get("priority", 50),
                )
                for h in provides_data.get("hooks", [])
            ],
            tools=[
                ToolProvide(
                    function=t["function"],
                    name=t.get("name", ""),
                )
                for t in provides_data.get("tools", [])
            ],
            skills=provides_data.get("skills", []),
        )

        requires_data = data.get("requires", {})
        requires = ExtensionRequires(
            permissions=requires_data.get("permissions", []),
            settings=requires_data.get("settings", []),
        )

        integrity_data = data.get("integrity", {})
        integrity = ExtensionIntegrity(
            files=integrity_data.get("files", {}),
        )

        return cls(
            id=data["id"],
            name=data["name"],
            version=data.get("version", "1.0.0"),
            description=data.get("description", ""),
            enabled=data.get("enabled", True),
            provides=provides,
            requires=requires,
            config=data.get("config", {}),
            integrity=integrity,
        )
