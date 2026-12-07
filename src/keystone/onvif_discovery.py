"""Credential-gated WS-Discovery, adapted from Anton Petrov's PR #127 (14c4a1b)."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import uuid
from contextlib import suppress
from dataclasses import dataclass

import aiohttp
from yarl import URL

from .config import normalize_mac
from .onvif_client import (
    DEVICE,
    MEDIA,
    SCHEMA,
    SOAP,
    WSA04,
    ProtocolError,
    SoapClient,
    child,
    children,
    endpoint_url,
    parse_xml,
    text,
)

WSD = "http://schemas.xmlsoap.org/ws/2005/04/discovery"
NETWORK = "http://www.onvif.org/ver10/network/wsdl"
_DISCOVERY_TIME = 0.5
_PORT = 3702
_MAX_ENDPOINTS = 32


@dataclass(frozen=True)
class DeviceAddress:
    epr: str
    url: URL
    macs: frozenset[str]


def _probe_matches(data: bytes, message_id: str, hosts: set[str]) -> set[DeviceAddress]:
    try:
        root = parse_xml(data)
    except ProtocolError:
        return set()
    header = child(root, "Header", SOAP)
    if (root.namespaceURI != SOAP or root.localName != "Envelope"
            or text(child(header, "RelatesTo", WSA04)) != message_id
            or text(child(header, "Action", WSA04)) != WSD + "/ProbeMatches"):
        return set()
    matches = child(child(root, "Body", SOAP), "ProbeMatches", WSD)
    urls = set()
    for match in children(matches, "ProbeMatch", WSD):
        ref = child(match, "EndpointReference", WSA04)
        epr = text(child(ref, "Address", WSA04))
        if not epr:
            continue
        macs = set()
        for scope in text(child(match, "Scopes", WSD)).split():
            prefix, _, value = scope.lower().rpartition("/")
            if prefix == "onvif://www.onvif.org/macaddress":
                with suppress(ValueError):
                    macs.add(normalize_mac(value))
        for address in text(child(match, "XAddrs", WSD)).split():
            with suppress(ProtocolError):
                url = endpoint_url(address)
                if url.host in hosts and len(urls) < _MAX_ENDPOINTS:
                    urls.add(DeviceAddress(epr, url, frozenset(macs)))
    return urls


async def _probe_device(host: str, family: int, peer: tuple) -> set[DeviceAddress]:
    ip = ipaddress.ip_address(peer[0])
    if ip.is_unspecified or ip.is_multicast or str(ip) == "255.255.255.255":
        return set()
    message_id = f"urn:uuid:{uuid.uuid4()}"
    probe = (f'<s:Envelope xmlns:s="{SOAP}" xmlns:a="{WSA04}" xmlns:d="{WSD}" xmlns:dn="{NETWORK}">'
             f'<s:Header><a:Action>{WSD}/Probe</a:Action><a:MessageID>{message_id}</a:MessageID>'
             '<a:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To></s:Header>'
             '<s:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></s:Body></s:Envelope>').encode()
    loop = asyncio.get_running_loop()
    found = set()
    # Select the paired stream's route on multihomed hosts. Discovery carries no credentials.
    with socket.socket(family, socket.SOCK_DGRAM) as route, socket.socket(family, socket.SOCK_DGRAM) as sock:
        route.connect(peer)
        local = route.getsockname()
        sock.bind((local[0], 0, *local[2:]))
        sock.setblocking(False)
        if family == socket.AF_INET:
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(local[0]))
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
            group = ("239.255.255.250", _PORT)
        else:
            scope = peer[3] or local[3]
            group = ("ff02::c", _PORT, 0, scope)
        await loop.sock_sendto(sock, probe, peer)
        with suppress(OSError):
            await loop.sock_sendto(sock, probe, group)
        with suppress(TimeoutError):
            async with asyncio.timeout(_DISCOVERY_TIME):
                for _ in range(128):
                    data, sender = await loop.sock_recvfrom(sock, 65535)
                    if sender[:2] == peer[:2]:
                        found.update(_probe_matches(data, message_id, {host, peer[0]}))
                        if len(found) >= _MAX_ENDPOINTS:
                            break
    return found


async def _device_urls(host: str) -> set[DeviceAddress]:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise ProtocolError("Camera host must be a literal IP") from None
    family = socket.AF_INET if ip.version == 4 else socket.AF_INET6
    peer = (str(ip), _PORT) if ip.version == 4 else (str(ip), _PORT, 0, 0)
    return await _probe_device(host, family, peer)


async def discover_media(session: aiohttp.ClientSession, stream: URL, device_id: str,
                         *, timeout: float = 2.0) -> tuple[SoapClient, URL]:
    """Pin SOAP to one origin; enable credentials only for a verified MAC.

    Without MAC proof, a single EPR may be read anonymously. The caller must
    still verify the exact paired profile URI and its nonempty SourceToken.
    """
    mac = ""
    with suppress(ValueError):
        mac = normalize_mac(device_id)
    matches: dict[str, set[URL]] = {}
    candidates: dict[str, set[URL]] = {}
    for address in sorted(await _device_urls(stream.host), key=lambda a: (a.epr, str(a.url))):
        if address.url.host != stream.host:
            continue
        candidates.setdefault(address.epr, set()).add(address.url)
        if not mac:
            continue
        if address.macs:
            if mac in address.macs:
                matches.setdefault(address.epr, set()).add(address.url)
            continue
        try:
            anonymous = SoapClient(session, address.url, timeout=timeout)
            response = await anonymous.call(address.url, "GetNetworkInterfaces")
        except (aiohttp.ClientError, OSError, ProtocolError, TimeoutError):
            continue
        for interface in children(response, "NetworkInterfaces", DEVICE):
            hw = text(child(child(interface, "Info", SCHEMA), "HwAddress", SCHEMA))
            with suppress(ValueError):
                if normalize_mac(hw) == mac:
                    matches.setdefault(address.epr, set()).add(address.url)
                    break
    verified = bool(matches)
    endpoints = matches or candidates
    if len(endpoints) != 1:
        raise ProtocolError("Camera identity unavailable or ambiguous")
    # Prefer HTTPS; never retry HTTP after certificate/auth/protocol failure.
    device = min(next(iter(endpoints.values())), key=lambda u: (u.scheme != "https", str(u)))
    username, password = (stream.user or "", stream.password or "") if verified else ("", "")
    client = SoapClient(session, device, username, password, timeout=timeout)
    # Unsupported UTC must not prevent anonymous or HTTP-Digest-only access.
    with suppress(ProtocolError, TimeoutError):
        await client.sync_clock()
    response = None
    with suppress(ProtocolError):
        response = await client.call(device, "GetServices", "<tds:IncludeCapability>false</tds:IncludeCapability>")
    media = [text(child(service, "XAddr", DEVICE))
             for service in children(response, "Service", DEVICE)
             if text(child(service, "Namespace", DEVICE)) == MEDIA]
    if not media:
        response = await client.call(device, "GetCapabilities", "<tds:Category>Media</tds:Category>")
        media = [text(child(child(child(response, "Capabilities", DEVICE), "Media", SCHEMA), "XAddr", SCHEMA))]
    if len(set(media)) != 1:
        raise ProtocolError("Ambiguous media service")
    return client, endpoint_url(media[0], device)
