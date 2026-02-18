"""ManageGitea tool -- Gitea REST API wrapper."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import _gitea_state as gitea_state

_ACTIONS = [
    "repo_list",
    "repo_create",
    "repo_delete",
    "repo_info",
    "push",
    "user_info",
]


def _get_token() -> str:
    """Lees API token uit env var of .env bestand."""
    token = os.environ.get(gitea_state.token_env, "")
    if not token:
        # Fallback: lees direct uit .env (pydantic-settings zet vars niet in os.environ)
        try:
            from dotenv import dotenv_values

            # _ext_dir = data/extensions/gitea — 3 niveaus omhoog = project root
            env_path = Path(_ext_dir).parent.parent.parent / ".env"
            if env_path.exists():
                token = dotenv_values(str(env_path)).get(gitea_state.token_env, "")
        except Exception:
            pass
    if not token:
        raise ValueError(
            f"Gitea token niet gevonden. Stel {gitea_state.token_env} in via .env"
        )
    return token


def _headers() -> dict[str, str]:
    return {"Authorization": f"token {_get_token()}", "Content-Type": "application/json"}


def _api(path: str) -> str:
    """Bouw volledige API URL."""
    return f"{gitea_state.gitea_url}/api/v1{path}"


class ManageGitea(Tool):
    name = "manage_gitea"
    description = (
        "Beheer de Gitea git server: repositories, gebruikers en code pushen. "
        "Acties: repo_list, repo_create, repo_delete, repo_info, push, user_info."
    )
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        if not gitea_state.gitea_url:
            return "Error: Gitea extensie niet geinitialiseerd."

        action = kwargs.get("action", "").strip()
        if not action:
            return f"Error: 'action' is verplicht. Kies uit: {', '.join(_ACTIONS)}."

        handler = {
            "repo_list": self._repo_list,
            "repo_create": self._repo_create,
            "repo_delete": self._repo_delete,
            "repo_info": self._repo_info,
            "push": self._push,
            "user_info": self._user_info,
        }.get(action)

        if not handler:
            return f"Error: Onbekende actie '{action}'. Kies uit: {', '.join(_ACTIONS)}."

        try:
            return await handler(**kwargs)
        except ValueError as e:
            return f"Error: {e}"
        except httpx.HTTPStatusError as e:
            return f"Gitea API fout {e.response.status_code}: {e.response.text[:500]}"
        except httpx.HTTPError as e:
            return f"Gitea verbindingsfout: {e}"
        except Exception as e:
            logger.exception("Gitea tool fout bij actie '{}'", action)
            return f"Error: {e}"

    async def _repo_list(self, **kwargs: Any) -> str:
        owner = kwargs.get("owner", gitea_state.default_owner)
        limit = min(int(kwargs.get("limit", 50)), 200)

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                _api(f"/repos/search"),
                headers=_headers(),
                params={"owner": owner, "limit": limit, "sort": "updated"},
            )
            resp.raise_for_status()
            repos = resp.json().get("data", [])

        if not repos:
            return f"Geen repositories gevonden voor '{owner}'."

        lines = [f"Repositories voor {owner} ({len(repos)}):"]
        for r in repos:
            private = "[privé]" if r.get("private") else "[publiek]"
            lines.append(f"  {r['name']} {private} — {r.get('description', '')}".rstrip())
            lines.append(f"    {r['clone_url']}")
        return "\n".join(lines)

    async def _repo_create(self, **kwargs: Any) -> str:
        name = kwargs.get("name", "").strip()
        if not name:
            return "Error: 'name' is verplicht."

        description = kwargs.get("description", "")
        private = bool(kwargs.get("private", True))
        auto_init = bool(kwargs.get("auto_init", False))

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                _api("/user/repos"),
                headers=_headers(),
                json={
                    "name": name,
                    "description": description,
                    "private": private,
                    "auto_init": auto_init,
                },
            )
            resp.raise_for_status()
            repo = resp.json()

        clone_url = repo.get("clone_url", "")
        vis = "privé" if private else "publiek"
        return (
            f"Repository '{name}' aangemaakt ({vis}).\n"
            f"Clone URL: {clone_url}\n"
            f"SSH: {repo.get('ssh_url', '')}"
        )

    async def _repo_delete(self, **kwargs: Any) -> str:
        owner = kwargs.get("owner", gitea_state.default_owner)
        name = kwargs.get("name", "").strip()
        if not name:
            return "Error: 'name' is verplicht."

        confirm = kwargs.get("confirm", False)
        if not confirm:
            return (
                f"Bevestiging vereist om '{owner}/{name}' te verwijderen. "
                "Voeg confirm: true toe."
            )

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.delete(
                _api(f"/repos/{owner}/{name}"),
                headers=_headers(),
            )
            resp.raise_for_status()

        return f"Repository '{owner}/{name}' verwijderd."

    async def _repo_info(self, **kwargs: Any) -> str:
        owner = kwargs.get("owner", gitea_state.default_owner)
        name = kwargs.get("name", "").strip()
        if not name:
            return "Error: 'name' is verplicht."

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                _api(f"/repos/{owner}/{name}"),
                headers=_headers(),
            )
            resp.raise_for_status()
            r = resp.json()

        return (
            f"Repository: {r['full_name']}\n"
            f"Beschrijving: {r.get('description', '-')}\n"
            f"Zichtbaarheid: {'privé' if r.get('private') else 'publiek'}\n"
            f"Clone URL: {r.get('clone_url', '-')}\n"
            f"SSH: {r.get('ssh_url', '-')}\n"
            f"Default branch: {r.get('default_branch', 'main')}\n"
            f"Stars: {r.get('stars_count', 0)} | Forks: {r.get('forks_count', 0)}\n"
            f"Bijgewerkt: {r.get('updated', '-')}"
        )

    async def _push(self, **kwargs: Any) -> str:
        """Push de huidige CortexBot repository naar Gitea."""
        owner = kwargs.get("owner", gitea_state.default_owner)
        name = kwargs.get("name", "cortexbot")
        branch = kwargs.get("branch", "main")
        remote_name = kwargs.get("remote_name", "gitea")

        # Bepaal de repo root (3 niveaus omhoog vanuit data/extensions/gitea/)
        repo_root = Path(_ext_dir).parent.parent.parent
        if not (repo_root / ".git").is_dir():
            return f"Error: Geen git repository gevonden op {repo_root}."

        token = _get_token()
        # Bouw authenticated URL zodat er geen wachtwoord prompt is
        base_url = gitea_state.gitea_url.replace("https://", "").replace("http://", "")
        scheme = "https" if gitea_state.gitea_url.startswith("https") else "http"
        push_url = f"{scheme}://{owner}:{token}@{base_url}/{owner}/{name}.git"

        async def _git(*args: str) -> tuple[int, str, str]:
            result = await asyncio.to_thread(
                subprocess.run,  # noqa: S603
                ["git", *args],
                capture_output=True,
                text=True,
                cwd=str(repo_root),
            )
            return result.returncode, result.stdout.strip(), result.stderr.strip()

        # Voeg remote toe als die er nog niet is
        rc, out, err = await _git("remote", "get-url", remote_name)
        if rc != 0:
            rc, out, err = await _git("remote", "add", remote_name, push_url)
            if rc != 0:
                return f"Error bij toevoegen remote: {err}"
            logger.info("Gitea remote '{}' toegevoegd", remote_name)
        else:
            # Update URL (token kan veranderd zijn)
            await _git("remote", "set-url", remote_name, push_url)

        # Push
        rc, out, err = await _git("push", remote_name, branch)
        if rc != 0:
            # Probeer met --set-upstream bij eerste push
            rc, out, err = await _git("push", "--set-upstream", remote_name, branch)
            if rc != 0:
                return f"Push mislukt:\n{err}"

        result = (
            f"Gepushed naar {gitea_state.gitea_url}/{owner}/{name} (branch: {branch}).\n"
            f"Clone URL: {scheme}://{base_url}/{owner}/{name}.git"
        )

        # Stuur code_update broadcast via NATS zodat andere nodes automatisch updaten
        try:
            import sys as _sys
            _nats_ext = str(Path(_ext_dir).parent / "nats")
            if _nats_ext not in _sys.path:
                _sys.path.insert(0, _nats_ext)
            import _nats_state as _ns  # noqa: PLC0415
            if _ns.bus:
                await _ns.bus.broadcast({"type": "code_update", "branch": branch})
                result += "\nCode update broadcast verstuurd via NATS."
        except Exception:
            pass

        return result

    async def _user_info(self, **kwargs: Any) -> str:
        username = kwargs.get("username", "")

        async with httpx.AsyncClient(timeout=10.0) as client:
            if username:
                resp = await client.get(_api(f"/users/{username}"), headers=_headers())
            else:
                resp = await client.get(_api("/user"), headers=_headers())
            resp.raise_for_status()
            u = resp.json()

        return (
            f"Gebruiker: {u.get('login', '-')}\n"
            f"Naam: {u.get('full_name', '-')}\n"
            f"Email: {u.get('email', '-')}\n"
            f"Admin: {u.get('is_admin', False)}\n"
            f"Repos: {u.get('repos_created', '-')}\n"
            f"Gitea: {gitea_state.gitea_url}/{u.get('login', '')}"
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": _ACTIONS,
                    "description": "De actie om uit te voeren.",
                },
                "name": {
                    "type": "string",
                    "description": "Repository naam. Verplicht voor repo_create, repo_delete, repo_info, push.",
                },
                "owner": {
                    "type": "string",
                    "description": f"Gitea gebruiker of org (default: {gitea_state.default_owner or 'geconfigureerd'}). Optioneel.",
                },
                "description": {
                    "type": "string",
                    "description": "Repository beschrijving (voor repo_create).",
                },
                "private": {
                    "type": "boolean",
                    "description": "Privé repository aanmaken (default: true, voor repo_create).",
                },
                "auto_init": {
                    "type": "boolean",
                    "description": "README aanmaken bij repo aanmaken (default: false).",
                },
                "confirm": {
                    "type": "boolean",
                    "description": "Bevestiging voor destructieve acties zoals repo_delete.",
                },
                "branch": {
                    "type": "string",
                    "description": "Branch om te pushen (default: main, voor push).",
                },
                "remote_name": {
                    "type": "string",
                    "description": "Naam van de git remote (default: gitea, voor push).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximaal aantal resultaten (voor repo_list, default: 50).",
                },
                "username": {
                    "type": "string",
                    "description": "Gitea gebruikersnaam (voor user_info, default: ingelogde gebruiker).",
                },
            },
            "required": ["action"],
        }
