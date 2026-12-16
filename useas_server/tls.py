"""Encrypted connections (wss://) between the phone and this PC.

The PC makes its own self-signed certificate once and keeps it. There is no certificate
authority on a home network, so the phone trusts the certificate by its SHA-256 fingerprint
("pinning"): it learns the fingerprint from the QR code (safest) or the first time it connects,
and from then on refuses any other certificate. Everything over the encrypted port (keys you
type, passwords, files, clipboard, screen) can't be read or changed by others on the Wi-Fi.

The plain ws:// port stays open for older Use As apps.
"""

import datetime
import hashlib
import hmac
import ipaddress
import secrets
import socket
import ssl
from pathlib import Path

CERT_NAME = "useas_cert.pem"
KEY_NAME = "useas_key.pem"


def available():
    try:
        import cryptography  # noqa: F401
        return True
    except ImportError:
        return False


def _make_certificate(cert_path: Path, key_path: Path, common_name: str):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, (common_name or "Use As Server")[:60]),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Use As"),
    ])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        # Pinned by fingerprint, so expiry isn't checked by the phone; keep it long anyway.
        .not_valid_after(now + datetime.timedelta(days=365 * 20))
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName("useas.local"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    try:
        key_path.chmod(0o600)
    except OSError:
        pass
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def load_or_create(settings_dir: Path, common_name: str = ""):
    """(ssl.SSLContext, fingerprint hex) or (None, "") when encryption isn't available."""
    if not available():
        return None, ""
    cert_path = Path(settings_dir) / CERT_NAME
    key_path = Path(settings_dir) / KEY_NAME
    if not (cert_path.exists() and key_path.exists()):
        _make_certificate(cert_path, key_path, common_name or socket.gethostname())
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(cert_path), str(key_path))
    return ctx, fingerprint(cert_path)


def fingerprint(cert_path: Path) -> str:
    """SHA-256 of the certificate (DER), lowercase hex: what the phone pins."""
    der = ssl.PEM_cert_to_DER_cert(Path(cert_path).read_text())
    return hashlib.sha256(der).hexdigest()


def reset(settings_dir: Path):
    """New certificate next start (phones will need to re-pair: scan the QR again)."""
    for n in (CERT_NAME, KEY_NAME):
        try:
            (Path(settings_dir) / n).unlink()
        except OSError:
            pass


# --- challenge-response pairing ------------------------------------------------------------
# Instead of sending the password, the phone proves it knows it: HMAC-SHA256(password, nonce).
# The nonce is new for every connection, so a recorded answer is useless later.

def new_nonce() -> str:
    return secrets.token_hex(16)


def hmac_answer(secret: str, nonce: str) -> str:
    return hmac.new(secret.encode(), nonce.encode(), hashlib.sha256).hexdigest()


def check_answer(answer: str, nonce: str, secrets_list) -> bool:
    answer = (answer or "").strip().lower()
    ok = False
    for s in secrets_list:
        if s and nonce:
            ok |= hmac.compare_digest(answer.encode(), hmac_answer(s, nonce).encode())
    return ok
