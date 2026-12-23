"""Mutual-TLS (mTLS) streaming server, client, and local cert generator."""

from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
import socket
import ssl
import struct
from typing import Any, Dict, Tuple

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


def _gen_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _write_pem(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def generate_dev_certs(out_dir: str) -> Dict[str, str]:
    """Generate ephemeral local CA, server, and client certs for mTLS."""
    now = datetime.now(timezone.utc)
    ca_key = _gen_key()
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "PrivacyCam-Dev-CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )

    def _sign_leaf(cn: str, san_ip: str = "127.0.0.1") -> Tuple[rsa.RSAPrivateKey, x509.Certificate]:
        key = _gen_key()
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=7))
            .add_extension(
                x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(san_ip))]),
                critical=False,
            )
            .sign(ca_key, hashes.SHA256())
        )
        return key, cert

    srv_key, srv_cert = _sign_leaf("privacy-cam-server")
    cli_key, cli_cert = _sign_leaf("privacy-cam-client")

    paths = {
        "ca_cert": os.path.join(out_dir, "ca.crt"),
        "server_cert": os.path.join(out_dir, "server.crt"),
        "server_key": os.path.join(out_dir, "server.key"),
        "client_cert": os.path.join(out_dir, "client.crt"),
        "client_key": os.path.join(out_dir, "client.key"),
    }

    _write_pem(paths["ca_cert"], ca_cert.public_bytes(serialization.Encoding.PEM))
    _write_pem(paths["server_cert"], srv_cert.public_bytes(serialization.Encoding.PEM))
    _write_pem(
        paths["server_key"],
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    _write_pem(paths["client_cert"], cli_cert.public_bytes(serialization.Encoding.PEM))
    _write_pem(
        paths["client_key"],
        cli_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    return paths


def send_frame_tls(conn: ssl.SSLSocket, metadata: Dict[str, Any], jpeg_bytes: bytes) -> None:
    """Send length-prefixed JSON metadata + JPEG bytes over an mTLS socket."""
    meta_bytes = json.dumps(metadata).encode("utf-8")
    header = struct.pack("!II", len(meta_bytes), len(jpeg_bytes))
    conn.sendall(header + meta_bytes + jpeg_bytes)


def recv_frame_tls(conn: ssl.SSLSocket) -> Tuple[Dict[str, Any], bytes]:
    """Receive length-prefixed JSON metadata + JPEG bytes from an mTLS socket."""
    def _recv_exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("TLS stream closed")
            buf.extend(chunk)
        return bytes(buf)

    meta_len, img_len = struct.unpack("!II", _recv_exact(8))
    meta = json.loads(_recv_exact(meta_len).decode("utf-8"))
    img = _recv_exact(img_len)
    return meta, img


def create_mtls_server_context(ca_cert: str, server_cert: str, server_key: str) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=server_cert, keyfile=server_key)
    ctx.load_verify_locations(cafile=ca_cert)
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def create_mtls_client_context(ca_cert: str, client_cert: str, client_key: str) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=client_cert, keyfile=client_key)
    ctx.load_verify_locations(cafile=ca_cert)
    ctx.check_hostname = False
    return ctx
