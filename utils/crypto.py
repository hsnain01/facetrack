"""Cryptographic utilities for encrypting and decrypting face embeddings."""

import logging
import os
import pickle
from typing import Union

import numpy as np
from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)

KeyLike = Union[bytes, str]


def _coerce_key(key: KeyLike) -> bytes:
    """Ensure a Fernet key is represented as bytes."""
    if isinstance(key, str):
        return key.encode("utf-8")
    return key


def generate_key(key_path: str) -> bytes:
    """Generate a new Fernet key, save it to key_path, and return the key bytes."""
    key = Fernet.generate_key()
    abs_path = os.path.abspath(key_path)
    parent_dir = os.path.dirname(abs_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(abs_path, "wb") as f:
        f.write(key)

    try:
        os.chmod(abs_path, 0o600)
    except OSError:
        pass

    logger.info("Generated new Fernet key at %s", abs_path)
    return key


def load_key(key_path: str) -> bytes:
    """Load an existing Fernet key from key_path."""
    if not os.path.exists(key_path):
        raise FileNotFoundError(f"Encryption key file not found: {key_path}")

    with open(key_path, "rb") as f:
        key = f.read().strip()

    if not key:
        raise ValueError(f"Encryption key file is empty: {key_path}")
    return key


def encrypt_embedding(embedding: np.ndarray, key: KeyLike) -> bytes:
    """Serialize and encrypt a numpy embedding array using Fernet."""
    arr = np.asarray(embedding)
    payload = pickle.dumps(arr, protocol=pickle.HIGHEST_PROTOCOL)
    fernet = Fernet(_coerce_key(key))
    return fernet.encrypt(payload)


def decrypt_embedding(encrypted: bytes, key: KeyLike) -> np.ndarray:
    """Decrypt and deserialize bytes back into a numpy embedding array."""
    fernet = Fernet(_coerce_key(key))
    payload = fernet.decrypt(encrypted)
    arr = pickle.loads(payload)
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    return arr
