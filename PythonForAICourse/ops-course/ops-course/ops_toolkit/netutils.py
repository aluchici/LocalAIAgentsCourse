"""Small, well-tested helpers for hostnames, IP addresses and subnets (module 1.1/1.3)."""
from __future__ import annotations

import ipaddress
import re

HOSTNAME_RE = re.compile(r"^(?P<site>[a-z]+\d*)-(?P<role>[a-z]+)(?:-(?P<app>[a-z]+))?-(?P<num>\d{2})$")


def normalize_hostname(name: str) -> str:
    """Return a hostname trimmed and lower-cased.

    >>> normalize_hostname("  DC1-CORE-01 ")
    'dc1-core-01'
    """
    return name.strip().lower()


def parse_hostname(name: str) -> dict | None:
    """Split a lab hostname into its parts, or None if it does not follow the convention.

    >>> parse_hostname("dc1-srv-db-03")
    {'site': 'dc1', 'role': 'srv', 'app': 'db', 'num': 3}
    """
    m = HOSTNAME_RE.match(normalize_hostname(name))
    if not m:
        return None
    d = m.groupdict()
    d["num"] = int(d["num"])
    return d


def is_valid_ip(value: str) -> bool:
    """True if value is a valid IPv4 or IPv6 address.

    >>> is_valid_ip("10.10.0.300")
    False
    """
    try:
        ipaddress.ip_address(str(value).strip())
        return True
    except ValueError:
        return False


def ip_in_subnet(ip: str, subnet: str) -> bool:
    """True if ip belongs to subnet (CIDR).

    >>> ip_in_subnet("10.10.1.7", "10.10.0.0/22")
    True
    """
    return ipaddress.ip_address(ip.strip()) in ipaddress.ip_network(subnet.strip(), strict=False)


def is_internal(ip: str) -> bool:
    """True for private (RFC 1918) addresses."""
    return ipaddress.ip_address(ip.strip()).is_private and not is_documentation(ip)


def is_documentation(ip: str) -> bool:
    """True for RFC 5737 documentation ranges (our 'external' addresses in the lab)."""
    addr = ipaddress.ip_address(ip.strip())
    return any(addr in ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24"))


def subnet_info(cidr: str) -> dict:
    """Key facts about a subnet.

    >>> subnet_info("10.101.0.0/24")["usable_hosts"]
    254
    """
    net = ipaddress.ip_network(cidr.strip(), strict=False)
    usable = net.num_addresses - 2 if net.prefixlen < 31 else net.num_addresses
    hosts = list(net.hosts()) if net.num_addresses <= 65536 else []
    return {"network": str(net.network_address), "prefixlen": net.prefixlen, "netmask": str(net.netmask),
            "broadcast": str(net.broadcast_address), "usable_hosts": usable,
            "first_host": str(hosts[0]) if hosts else None, "last_host": str(hosts[-1]) if hosts else None}
