"""TLS setup for outbound HTTP.

Many networks (corporate proxies, antivirus "HTTPS scanning") re-sign TLS traffic with a local
root certificate that lives only in the OS trust store. Python's `requests` uses certifi's
bundle and curl_cffi (used by yfinance) ships its own, so both fail with "unable to get local
issuer certificate" on such machines.

- `configure_tls()` makes the stdlib `ssl` module (and thus requests/urllib3/httpx) use the OS
  trust store via `truststore`. On Linux/Docker this is harmless.
- `ca_bundle_path()` writes certifi + OS roots to one PEM file for libraries that need a file
  path (curl_cffi).
"""

from __future__ import annotations

import logging
import ssl
import sys
from functools import lru_cache
from pathlib import Path

import certifi

from backend.core.config import get_settings

log = logging.getLogger(__name__)
_configured = False


def configure_tls() -> None:
    global _configured
    if _configured or not get_settings().use_system_certs:
        return
    import truststore

    truststore.inject_into_ssl()
    _configured = True
    log.debug("TLS: using the operating-system trust store")


@lru_cache(maxsize=1)
def ca_bundle_path() -> str:
    """Path to a PEM bundle containing certifi's roots plus the OS trust store."""
    if not get_settings().use_system_certs:
        return certifi.where()
    # Read the OS stores directly: after truststore.inject_into_ssl(), ssl.SSLContext is
    # truststore's class, whose get_ca_certs() raises NotImplementedError.
    system_pems: list[str] = []
    if sys.platform == "win32":
        for store in ("ROOT", "CA"):
            for cert, encoding, _trust in ssl.enum_certificates(store):  # type: ignore[attr-defined,unused-ignore]
                if encoding == "x509_asn":
                    system_pems.append(ssl.DER_cert_to_PEM_cert(cert))
    else:
        cafile = ssl.get_default_verify_paths().openssl_cafile
        if cafile and Path(cafile).exists():
            system_pems.append(Path(cafile).read_text())
    out = get_settings().cache_dir / "ca-bundle.pem"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(Path(certifi.where()).read_text() + "\n" + "\n".join(system_pems))
    return str(out)
