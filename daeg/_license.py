"""License check -- runs at package import time.

License file format (JSON): {"payload": "<base64>", "signature": "<base64>"}
payload (base64-decoded JSON): {"customer": str, "expires": "YYYY-MM-DD",
"tier": str, "issued": "YYYY-MM-DD"}

The public key below only verifies signatures made with the matching
private key, which never ships in this package -- it lives outside any
repo, only I hold it, and only I sign license files.
"""
import base64
import json
import os
from datetime import date, datetime

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

_PUBLIC_KEY_HEX = "e806e8b9a3ce675f8875522c89af950c3c98ace38c9c3e9d399fb03ce65a554d"


class LicenseError(RuntimeError):
    pass


def _license_path() -> str:
    env_path = os.environ.get("DAEG_LICENSE_FILE")
    if env_path:
        return env_path
    return os.path.join(os.path.expanduser("~"), ".daeg", "license.key")


def _load_license_file(path: str) -> dict:
    if not os.path.exists(path):
        raise LicenseError(
            f"No DAEG license found at {path!r}. Set DAEG_LICENSE_FILE to "
            f"point at your license file, or contact itorusat@gmail.com "
            f"to obtain one."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify_license(path: str | None = None) -> dict:
    """Verify signature and expiry. Returns the license payload dict.
    Raises LicenseError on any failure (missing file, bad signature,
    malformed payload, expired)."""
    path = path or _license_path()
    envelope = _load_license_file(path)

    try:
        payload_b64 = envelope["payload"]
        sig_b64 = envelope["signature"]
    except (KeyError, TypeError) as e:
        raise LicenseError(f"Malformed license file at {path!r}: {e}") from e

    payload_bytes = base64.b64decode(payload_b64)
    signature = base64.b64decode(sig_b64)

    public_key = Ed25519PublicKey.from_public_bytes(
        bytes.fromhex(_PUBLIC_KEY_HEX))
    try:
        public_key.verify(signature, payload_bytes)
    except InvalidSignature as e:
        raise LicenseError(
            f"License signature invalid at {path!r} -- file was tampered "
            f"with or is not a genuine DAEG license."
        ) from e

    payload = json.loads(payload_bytes)
    try:
        expires = datetime.strptime(payload["expires"], "%Y-%m-%d").date()
    except (KeyError, ValueError) as e:
        raise LicenseError(f"License payload missing/invalid 'expires': {e}") from e

    if date.today() > expires:
        raise LicenseError(
            f"DAEG license for {payload.get('customer', '?')!r} expired on "
            f"{expires.isoformat()}. Contact itorusat@gmail.com to renew."
        )
    return payload


def check_license_or_exit() -> dict:
    """Called on package import. Fails loudly and immediately -- no
    silent degraded mode, no partial functionality without a license."""
    try:
        return verify_license()
    except LicenseError as e:
        raise ImportError(str(e)) from e
