"""Fernet encryptie met PBKDF2 key derivatie voor de Vault extensie."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

# Canary value om te valideren dat de master key correct is bij startup
CANARY_PLAINTEXT = b"cortexbot-vault-canary-v1"


def derive_key(passphrase: str, salt: bytes) -> bytes:
    """Leid een Fernet key af van een passphrase + salt via PBKDF2-SHA256."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=480_000,
    )
    raw = kdf.derive(passphrase.encode("utf-8"))
    return base64.urlsafe_b64encode(raw)


def get_or_create_salt(salt_path: Path) -> bytes:
    """Lees bestaande salt of genereer een nieuwe (16 bytes)."""
    if salt_path.exists():
        return salt_path.read_bytes()
    salt = os.urandom(16)
    salt_path.parent.mkdir(parents=True, exist_ok=True)
    salt_path.write_bytes(salt)
    return salt


def make_fernet(passphrase: str, salt: bytes) -> Fernet:
    """Maak een Fernet instance van passphrase + salt."""
    key = derive_key(passphrase, salt)
    return Fernet(key)


def encrypt(fernet: Fernet, plaintext: str) -> str:
    """Encrypt een string, retourneer base64-encoded ciphertext."""
    return fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt(fernet: Fernet, ciphertext: str) -> str:
    """Decrypt een base64-encoded ciphertext naar plaintext string."""
    return fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")


def encrypt_canary(fernet: Fernet) -> str:
    """Maak een encrypted canary value voor key-validatie."""
    return encrypt(fernet, CANARY_PLAINTEXT.decode("utf-8"))


def validate_canary(fernet: Fernet, encrypted_canary: str) -> bool:
    """Valideer of de master key correct is via de canary value."""
    try:
        result = decrypt(fernet, encrypted_canary)
        return result == CANARY_PLAINTEXT.decode("utf-8")
    except (InvalidToken, Exception):
        return False
