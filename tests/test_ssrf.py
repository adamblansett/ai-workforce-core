"""Unit and httpx hook integration tests for ai_workforce_core.ssrf."""

from __future__ import annotations

import httpx
import pytest

from ai_workforce_core import SSRFBlockedError, SSRFGuard, validate_outbound_url


def _public_resolver(_host: str, _port: int) -> list[str]:
    return ["93.184.216.34"]


def test_allows_valid_public_https_url() -> None:
    guard = SSRFGuard(resolver=_public_resolver)
    url = "https://api.example.com/v1/webhook"
    assert guard.validate(url) == url
    assert validate_outbound_url(url, resolver=_public_resolver) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.com/v1/data",
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/_INFO",
        "ftp://example.com/file.txt",
        "javascript:alert(1)",
        "",
        "https://example.com/bad\nheader",
        "https://user:secret@api.example.com/resource",
    ],
)
def test_blocks_unsafe_schemes_whitespace_and_credentials(url: str) -> None:
    guard = SSRFGuard(resolver=_public_resolver)
    with pytest.raises(SSRFBlockedError):
        guard.validate(url)


def test_allow_http_hosts_allowlist() -> None:
    guard = SSRFGuard(allow_http_hosts={"legacy.example.com"}, resolver=_public_resolver)
    assert guard.validate("http://legacy.example.com/hook") == "http://legacy.example.com/hook"
    with pytest.raises(SSRFBlockedError):
        guard.validate("http://other.example.com/hook")


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost/admin",
        "https://LOCALHOST./admin",
        "https://api.localhost/admin",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://metadata.goog/computeMetadata/v1/",
        "https://instance-data/latest/meta-data/",
    ],
)
def test_blocks_localhost_and_cloud_metadata_hostnames(url: str) -> None:
    guard = SSRFGuard(resolve_dns=False)
    with pytest.raises(SSRFBlockedError):
        guard.validate(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/secret",
        "https://127.255.0.1/secret",
        "https://0.0.0.0/",
        "https://10.0.0.1/internal",
        "https://172.16.0.1/internal",
        "https://172.31.255.254/internal",
        "https://192.168.1.10/router",
        "https://169.254.169.254/latest/meta-data/",
        "https://100.64.0.1/cgnat",
        "https://100.127.255.254/cgnat",
        "https://224.0.0.1/multicast",
        "https://2130706433/",       # Decimal 127.0.0.1
        "https://0x7f000001/",       # Hex 127.0.0.1
        "https://0177.0.0.1/",       # Octal 127.0.0.1
    ],
)
def test_blocks_private_metadata_cgnat_and_obfuscated_ipv4(url: str) -> None:
    guard = SSRFGuard(resolve_dns=False)
    with pytest.raises(SSRFBlockedError):
        guard.validate(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://[::1]/",
        "https://[::]/",
        "https://[fd00:ec2::254]/latest/meta-data/",
        "https://[fe80::1]/",
        "https://[::ffff:127.0.0.1]/",
        "https://[::ffff:169.254.169.254]/",
        "https://[::ffff:10.0.0.1]/",
        "https://[::ffff:100.64.0.1]/",
        "https://[::ffff:93.184.216.34]/",
    ],
)
def test_blocks_ipv6_loopback_imds_and_ipv4_mapped_ipv6(url: str) -> None:
    guard = SSRFGuard(resolve_dns=False)
    with pytest.raises(SSRFBlockedError):
        guard.validate(url)


def test_blocks_dns_rebinding_and_mixed_answers() -> None:
    def rebinding_resolver(host: str, _port: int) -> list[str]:
        if host == "rebind.evil.test":
            return ["93.184.216.34", "169.254.169.254"]
        if host == "v6mapped.evil.test":
            return ["::ffff:127.0.0.1"]
        if host == "empty.evil.test":
            return []
        raise OSError("NXDOMAIN")

    guard = SSRFGuard(resolver=rebinding_resolver)
    with pytest.raises(SSRFBlockedError, match=r"169\.254\.169\.254"):
        guard.validate("https://rebind.evil.test/callback")

    with pytest.raises(SSRFBlockedError):
        guard.validate("https://v6mapped.evil.test/callback")

    with pytest.raises(SSRFBlockedError, match="no addresses"):
        guard.validate("https://empty.evil.test/callback")

    with pytest.raises(SSRFBlockedError, match="DNS resolution failed"):
        guard.validate("https://unknown.evil.test/callback")


def test_httpx_sync_hook_blocks_ssrf_and_allows_public() -> None:
    guard = SSRFGuard(resolver=_public_resolver)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True}))

    with guard.create_client(transport=transport) as client:
        ok_resp = client.get("https://api.example.com/health")
        assert ok_resp.status_code == 200

        with pytest.raises(SSRFBlockedError):
            client.get("https://169.254.169.254/latest/meta-data/")


async def test_httpx_async_hook_blocks_ssrf_and_allows_public() -> None:
    guard = SSRFGuard(resolver=_public_resolver)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True}))

    async with guard.create_async_client(transport=transport) as client:
        ok_resp = await client.get("https://api.example.com/health")
        assert ok_resp.status_code == 200

        with pytest.raises(SSRFBlockedError):
            await client.get("https://[::ffff:127.0.0.1]/internal")
