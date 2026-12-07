"""Bounded ONVIF SOAP primitives; no events, subscriptions, or motion policy.

Adapted from Anton Petrov's Keystone PR #127 (14c4a1b), onvif_events.py:
namespace-aware XML bounds, endpoint validation, Digest and WS-UsernameToken.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import secrets
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from urllib.parse import urlsplit
from xml.dom import Node
from xml.dom.expatbuilder import ExpatBuilderNS
from xml.dom.minidom import Element
from xml.parsers.expat import ExpatError
from xml.sax.saxutils import escape

import aiohttp
from yarl import URL

SOAP = "http://www.w3.org/2003/05/soap-envelope"
DEVICE = "http://www.onvif.org/ver10/device/wsdl"
MEDIA = "http://www.onvif.org/ver10/media/wsdl"
SCHEMA = "http://www.onvif.org/ver10/schema"
WSA04 = "http://schemas.xmlsoap.org/ws/2004/08/addressing"
_OASIS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-"
SECURITY = _OASIS + "wssecurity-secext-1.0.xsd"
UTILITY = _OASIS + "wssecurity-utility-1.0.xsd"
MAX_XML = 512 * 1024
_SERVICES = dict.fromkeys(
    ("GetSystemDateAndTime", "GetNetworkInterfaces", "GetServices", "GetCapabilities"), DEVICE
) | dict.fromkeys(("GetProfiles", "GetStreamUri"), MEDIA)


class ProtocolError(ValueError):
    """Static descriptions only: never include peer content, URLs or credentials."""


class _AuthenticationRequired(ProtocolError):
    pass


class _SoapBuilder(ExpatBuilderNS):
    _depth = 0

    def start_doctype_decl_handler(self, *_):
        raise ProtocolError("DTD in SOAP response")

    def start_element_handler(self, name, attributes):
        self._depth += 1
        if self._depth > 64:
            raise ProtocolError("Excessive SOAP nesting")
        super().start_element_handler(name, attributes)

    def end_element_handler(self, name):
        super().end_element_handler(name)
        self._depth -= 1


def parse_xml(data: bytes) -> Element:
    if len(data) > MAX_XML:
        raise ProtocolError("SOAP response too large")
    try:
        return _SoapBuilder().parseString(data).documentElement
    except (LookupError, ValueError, ExpatError):
        raise ProtocolError("Invalid SOAP XML") from None


def children(node: Element | None, name: str, *namespaces: str) -> Iterator[Element]:
    if node is not None:
        for child_node in node.childNodes:
            if (child_node.nodeType == Node.ELEMENT_NODE and child_node.localName == name
                    and child_node.namespaceURI in namespaces):
                yield child_node


def child(node: Element | None, name: str, *namespaces: str) -> Element | None:
    return next(children(node, name, *namespaces), None)


def text(node: Element | None, *, strip: bool = True) -> str:
    if node is None:
        return ""
    value = "".join(c.data for c in node.childNodes
                    if c.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE))
    return value.strip() if strip else value


def endpoint_url(value: str, base: URL | None = None) -> URL:
    """Literal-IP HTTP(S) endpoint, optionally relative to an exact SOAP origin."""
    try:
        if (not value or "\\" in value or any(c.isspace() or ord(c) < 32 for c in value)
                or "@" in urlsplit(value).netloc or "#" in value):
            raise ValueError
        url = URL(value, encoded=value.isascii())
        url = base.join(url) if base is not None else url
        if (url.scheme not in ("http", "https") or not url.host or url.user is not None
                or url.password is not None or url.port == 0 or "%" in url.host):
            raise ValueError
        ipaddress.ip_address(url.host)
        if base is not None and (url.scheme, url.host, url.port) != (base.scheme, base.host, base.port):
            raise ValueError
        return url
    except ValueError:
        raise ProtocolError("Invalid or cross-origin ONVIF endpoint") from None


class SoapClient:
    """Credentials may be provided only after the caller verifies this device's MAC.

    Every call is pinned to the initial SOAP origin, including Digest retries.
    Sessions must have no default auth/cookies/proxy and retain TLS verification.
    """

    def __init__(self, session: aiohttp.ClientSession, endpoint: URL, username: str = "",
                 password: str = "", *, timeout: float = 2.0):
        self.session = session
        self.endpoint = endpoint_url(str(endpoint))
        self.username = username
        self.password = password
        self.timeout = timeout
        self._wsse = False
        self._digest = (aiohttp.DigestAuthMiddleware(username, password, preemptive=False)
                        if username and ":" not in username else None)
        self._clock_offset: float | None = None

    def _security(self) -> str:
        if not self._wsse:
            return ""
        now = time.time() if self._clock_offset is None else time.monotonic() + self._clock_offset
        created = datetime.fromtimestamp(now, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        nonce = secrets.token_bytes(16)
        digest = hashlib.sha1(nonce + created.encode() + self.password.encode()).digest()
        return (f'<wsse:Security s:mustUnderstand="true" xmlns:wsse="{SECURITY}" xmlns:wsu="{UTILITY}">'
                f"<wsse:UsernameToken><wsse:Username>{escape(self.username)}</wsse:Username>"
                f'<wsse:Password Type="{_OASIS}username-token-profile-1.0#PasswordDigest">'
                f"{base64.b64encode(digest).decode()}</wsse:Password>"
                f'<wsse:Nonce EncodingType="{_OASIS}soap-message-security-1.0#Base64Binary">'
                f"{base64.b64encode(nonce).decode()}</wsse:Nonce><wsu:Created>{created}</wsu:Created>"
                "</wsse:UsernameToken></wsse:Security>")

    async def call(self, url: URL, name: str, fields: str = "") -> Element:
        url = endpoint_url(str(url), self.endpoint)
        # The bound includes both the challenge and authenticated retry.
        async with asyncio.timeout(self.timeout):
            try:
                return await self._request(url, name, fields)
            except _AuthenticationRequired:
                if not self.username or self._wsse:
                    raise
                self._wsse = True
                return await self._request(url, name, fields)

    async def _request(self, url: URL, name: str, fields: str) -> Element:
        namespace = _SERVICES[name]
        action = f"{namespace}/{name}"
        request = (f'<s:Envelope xmlns:s="{SOAP}" xmlns:rpc="{namespace}" '
                   f'xmlns:tds="{DEVICE}" xmlns:trt="{MEDIA}" xmlns:tt="{SCHEMA}">'
                   f"<s:Header>{self._security()}</s:Header><s:Body>"
                   f"<rpc:{name}>{fields}</rpc:{name}></s:Body></s:Envelope>")
        headers = {"Content-Type": f'application/soap+xml; charset=utf-8; action="{action}"',
                   "Accept-Encoding": "identity"}
        async with self.session.post(
            url, data=request.encode(), headers=headers, allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=self.timeout),
            middlewares=(self._digest,) if self._digest else (),
        ) as response:
            if response.status in (401, 403):
                raise _AuthenticationRequired("SOAP authentication required")
            if response.status not in (200, 400, 500):
                raise ProtocolError("Unexpected SOAP HTTP status")
            data = bytearray()
            async for chunk in response.content.iter_chunked(16384):
                if len(data) + len(chunk) > MAX_XML:
                    raise ProtocolError("SOAP response too large")
                data.extend(chunk)
        envelope = parse_xml(bytes(data))
        if envelope.namespaceURI != SOAP or envelope.localName != "Envelope":
            raise ProtocolError("Invalid SOAP envelope")
        body = child(envelope, "Body", SOAP)
        fault = child(body, "Fault", SOAP)
        if fault is not None:
            codes = {text(value).rsplit(":", 1)[-1]
                     for value in fault.getElementsByTagNameNS(SOAP, "Value")}
            if codes.intersection(("NotAuthorized", "FailedAuthentication")):
                raise _AuthenticationRequired("SOAP authentication required")
        reply = child(body, name + "Response", namespace)
        if response.status != 200 or fault is not None or reply is None:
            raise ProtocolError("SOAP fault or missing response")
        return reply

    async def sync_clock(self) -> None:
        reply = await self.call(self.endpoint, "GetSystemDateAndTime")
        utc = child(child(reply, "SystemDateAndTime", DEVICE), "UTCDateTime", SCHEMA)
        date, clock = child(utc, "Date", SCHEMA), child(utc, "Time", SCHEMA)
        try:
            stamp = datetime(*(int(text(child(node, name, SCHEMA))) for node, name in (
                (date, "Year"), (date, "Month"), (date, "Day"),
                (clock, "Hour"), (clock, "Minute"), (clock, "Second"))), tzinfo=UTC)
        except ValueError:
            raise ProtocolError("Missing or invalid camera UTC") from None
        self._clock_offset = stamp.timestamp() - time.monotonic()
