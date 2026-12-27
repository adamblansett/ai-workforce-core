"""Outbound URL SSRF guard with private/metadata IP blocking, IPv6 unwrapping, and DNS checks."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Collection
from typing import Any
from urllib.parse import urlsplit

import httpx

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
ResolverFn = Callable[[str, int], list[str]]

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.goog",
        "metadata.google.internal",
        "instance-data",
        "instance-data.ec2.internal",
    }
)

_BLOCKED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),          # Unspecified / "this network"
    ipaddress.IPv4Network("10.0.0.0/8"),         # RFC 1918 private
    ipaddress.IPv4Network("100.64.0.0/10"),      # RFC 6598 CGNAT / shared address space
    ipaddress.IPv4Network("127.0.0.0/8"),        # Loopback
    ipaddress.IPv4Network("169.254.0.0/16"),     # Link-local & AWS/GCP/Azure IMDS
    ipaddress.IPv4Network("172.16.0.0/12"),      # RFC 1918 private
    ipaddress.IPv4Network("192.0.0.0/24"),       # IETF protocol assignments
    ipaddress.IPv4Network("192.0.2.0/24"),       # TEST-NET-1
    ipaddress.IPv4Network("192.168.0.0/16"),     # RFC 1918 private
    ipaddress.IPv4Network("198.18.0.0/15"),      # Benchmarking
    ipaddress.IPv4Network("198.51.100.0/24"),    # TEST-NET-2
    ipaddress.IPv4Network("203.0.113.0/24"),     # TEST-NET-3
    ipaddress.IPv4Network("224.0.0.0/4"),        # Multicast
    ipaddress.IPv4Network("240.0.0.0/4"),        # Reserved / broadcast
)

_BLOCKED_IPV6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/128"),             # Unspecified
    ipaddress.IPv6Network("::1/128"),            # Loopback
    ipaddress.IPv6Network("::ffff:0:0/96"),      # IPv4-mapped IPv6
    ipaddress.IPv6Network("64:ff9b::/96"),       # NAT64 well-known prefix
    ipaddress.IPv6Network("100::/64"),           # Discard-only
    ipaddress.IPv6Network("2001:db8::/32"),      # Documentation
    ipaddress.IPv6Network("fc00::/7"),           # Unique local (incl. AWS fd00:ec2::254)
    ipaddress.IPv6Network("fe80::/10"),          # Link-local
    ipaddress.IPv6Network("ff00::/8"),           # Multicast
)


class SSRFBlockedError(ValueError):
    """Raised when an outbound URL violates SSRF security controls."""

    def __init__(self, url: str, reason: str) -> None:
        self.url = url
        self.reason = reason
        super().__init__(f"Outbound URL blocked by SSRFGuard ({reason}): {url}")


def _default_resolver(hostname: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            ip_str = sockaddr[0].split("%", 1)[0]
            if ip_str not in ips:
                ips.append(ip_str)
    return ips


def _parse_ip_literal(hostname: str) -> IPAddress | None:
    """Parse standard, IPv6-zone, or legacy integer/hex/octal IP literals."""
    cleaned = hostname.split("%", 1)[0]
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        pass

    # Detect non-canonical single-integer / hex IPv4 literals (e.g. 2130706433, 0x7f000001).
    try:
        as_int = int(cleaned, 0)
        if 0 <= as_int <= 0xFFFFFFFF:
            return ipaddress.IPv4Address(as_int)
    except ValueError:
        pass

    # Detect octal/hex dotted IPv4 forms (e.g. 0177.0.0.1).
    parts = cleaned.split(".")
    if len(parts) == 4 and all(parts):
        try:
            octets: list[int] = []
            for part in parts:
                if part.startswith(("0x", "0X")):
                    val = int(part, 16)
                elif len(part) > 1 and part.startswith("0"):
                    val = int(part, 8)
                else:
                    val = int(part, 10)
                if not (0 <= val <= 255):
                    return None
                octets.append(val)
            return ipaddress.IPv4Address(bytes(octets))
        except ValueError:
            return None

    return None


def _validate_ip_address(ip: IPAddress, url: str) -> None:
    """Validate that *ip* is globally routable and outside all blocked ranges."""
    if isinstance(ip, ipaddress.IPv6Address):
        # Unwrap embedded IPv4 addresses before network checks.
        if ip.ipv4_mapped is not None:
            _validate_ip_address(ip.ipv4_mapped, url)
            raise SSRFBlockedError(url, f"IPv4-mapped IPv6 address not permitted ({ip})")
        if ip.sixtofour is not None:
            _validate_ip_address(ip.sixtofour, url)
        if ip.teredo is not None:
            _validate_ip_address(ip.teredo[0], url)
            _validate_ip_address(ip.teredo[1], url)

        for net6 in _BLOCKED_IPV6_NETWORKS:
            if ip in net6:
                raise SSRFBlockedError(url, f"IPv6 address {ip} is in blocked range {net6}")
        if not ip.is_global:
            raise SSRFBlockedError(url, f"IPv6 address {ip} is non-global")
        return

    for net4 in _BLOCKED_IPV4_NETWORKS:
        if ip in net4:
            raise SSRFBlockedError(url, f"IPv4 address {ip} is in blocked range {net4}")
    if not ip.is_global:
        raise SSRFBlockedError(url, f"IPv4 address {ip} is non-global")


class SSRFGuard:
    """Outbound URL validator and ``httpx`` request hook defending against SSRF."""

    def __init__(
        self,
        *,
        allow_http_hosts: Collection[str] | None = None,
        allowed_hosts: Collection[str] | None = None,
        resolve_dns: bool = True,
        resolver: ResolverFn | None = None,
        block_userinfo: bool = True,
    ) -> None:
        self._allow_http_hosts: frozenset[str] = frozenset(
            h.strip().lower().rstrip(".") for h in (allow_http_hosts or ())
        )
        self._allowed_hosts: frozenset[str] | None = (
            frozenset(h.strip().lower().rstrip(".") for h in allowed_hosts)
            if allowed_hosts is not None
            else None
        )
        self._resolve_dns = resolve_dns
        self._resolver: ResolverFn = resolver if resolver is not None else _default_resolver
        self._block_userinfo = block_userinfo

    def validate(self, url: str) -> str:
        """Validate *url* against scheme, host, IP range, and DNS rebinding checks.

        Returns *url* unchanged if valid; raises :class:`SSRFBlockedError` otherwise.
        """
        if not url or any(ch.isspace() or ord(ch) < 32 for ch in url):
            raise SSRFBlockedError(url, "empty URL or illegal control/whitespace characters")

        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        hostname_raw = parsed.hostname
        if not hostname_raw:
            raise SSRFBlockedError(url, "missing hostname")

        if self._block_userinfo and (parsed.username is not None or parsed.password is not None):
            raise SSRFBlockedError(url, "embedded URL credentials are not permitted")

        hostname = hostname_raw.strip().lower().rstrip(".")
        if not hostname:
            raise SSRFBlockedError(url, "empty hostname")

        if scheme == "https":
            pass
        elif scheme == "http":
            if hostname not in self._allow_http_hosts:
                raise SSRFBlockedError(
                    url, f"plain HTTP scheme blocked for host '{hostname}' (HTTPS required)"
                )
        else:
            raise SSRFBlockedError(url, f"unsupported URL scheme '{scheme}'")

        if self._allowed_hosts is not None and hostname not in self._allowed_hosts:
            raise SSRFBlockedError(url, f"host '{hostname}' is not in allowed_hosts")

        if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(".localhost"):
            raise SSRFBlockedError(url, f"blocked local or metadata hostname '{hostname}'")

        literal_ip = _parse_ip_literal(hostname)
        if literal_ip is not None:
            _validate_ip_address(literal_ip, url)
            return url

        if self._resolve_dns:
            port = parsed.port or (443 if scheme == "https" else 80)
            try:
                resolved_ips = self._resolver(hostname, port)
            except OSError as err:
                raise SSRFBlockedError(
                    url, f"DNS resolution failed for '{hostname}': {err}"
                ) from err

            if not resolved_ips:
                raise SSRFBlockedError(
                    url, f"DNS resolution returned no addresses for '{hostname}'"
                )

            for raw_ip in resolved_ips:
                parsed_ip = _parse_ip_literal(raw_ip)
                if parsed_ip is None:
                    raise SSRFBlockedError(url, f"invalid resolved IP '{raw_ip}' for '{hostname}'")
                _validate_ip_address(parsed_ip, url)

        return url

    def httpx_request_hook(self, request: httpx.Request) -> None:
        """Synchronous ``httpx.Client`` event hook validating every outbound request."""
        self.validate(str(request.url))

    async def async_httpx_request_hook(self, request: httpx.Request) -> None:
        """Asynchronous ``httpx.AsyncClient`` event hook validating every outbound request."""
        self.validate(str(request.url))

    def create_client(self, **kwargs: Any) -> httpx.Client:
        """Create an ``httpx.Client`` with SSRF validation pre-attached."""
        hooks = dict(kwargs.pop("event_hooks", {}))
        request_hooks = list(hooks.get("request", []))
        request_hooks.insert(0, self.httpx_request_hook)
        hooks["request"] = request_hooks
        return httpx.Client(event_hooks=hooks, **kwargs)

    def create_async_client(self, **kwargs: Any) -> httpx.AsyncClient:
        """Create an ``httpx.AsyncClient`` with SSRF validation pre-attached."""
        hooks = dict(kwargs.pop("event_hooks", {}))
        request_hooks = list(hooks.get("request", []))
        request_hooks.insert(0, self.async_httpx_request_hook)
        hooks["request"] = request_hooks
        return httpx.AsyncClient(event_hooks=hooks, **kwargs)


def validate_outbound_url(
    url: str,
    *,
    allow_http_hosts: Collection[str] | None = None,
    allowed_hosts: Collection[str] | None = None,
    resolve_dns: bool = True,
    resolver: ResolverFn | None = None,
) -> str:
    """Convenience function validating *url* with a one-shot :class:`SSRFGuard`."""
    guard = SSRFGuard(
        allow_http_hosts=allow_http_hosts,
        allowed_hosts=allowed_hosts,
        resolve_dns=resolve_dns,
        resolver=resolver,
    )
    return guard.validate(url)
