"""Shared SOAP transport tests use real loopback HTTP, never camera services."""

import asyncio
import base64
import hashlib
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from urllib.request import parse_http_list, parse_keqv_list
from xml.etree import ElementTree as ET

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from keystone import onvif_client as client
from keystone.tls import build_server_ssl_context, ensure_device_certificate


@asynccontextmanager
async def server_for(handler):
    app = web.Application()
    app.router.add_post("/{path:.*}", handler)
    async with TestServer(app) as server:
        yield server


def soap(body):
    return web.Response(body=(f'<s:Envelope xmlns:s="{client.SOAP}" xmlns:d="{client.DEVICE}" '
                              f'xmlns:t="{client.SCHEMA}" xmlns:m="{client.MEDIA}">'
                              f"<s:Body>{body}</s:Body></s:Envelope>").encode())


def clock():
    return ("<d:GetSystemDateAndTimeResponse><d:SystemDateAndTime><t:UTCDateTime>"
            "<t:Time><t:Hour>4</t:Hour><t:Minute>5</t:Minute><t:Second>6</t:Second></t:Time>"
            "<t:Date><t:Year>2040</t:Year><t:Month>2</t:Month><t:Day>3</t:Day></t:Date>"
            "</t:UTCDateTime></d:SystemDateAndTime></d:GetSystemDateAndTimeResponse>")


async def test_http_digest_and_authenticated_clock():
    seen = []
    realm, nonce = "fixture", "abcdef"

    def digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    async def handle(req):
        envelope = ET.fromstring(await req.read())
        assert envelope.find(f".//{{{client.SECURITY}}}Security") is None
        operation = envelope.find(f"{{{client.SOAP}}}Body")[0].tag.split("}")[1]
        authorization = req.headers.get("Authorization")
        seen.append((operation, bool(authorization)))
        if not authorization:
            return web.Response(status=401, headers={"WWW-Authenticate": (
                f'Digest realm="{realm}", nonce="{nonce}", algorithm=SHA-256, qop="auth"')})
        fields = parse_keqv_list(parse_http_list(authorization.removeprefix("Digest ")))
        expected = digest(":".join((digest(f"viewer:{realm}:sample"), nonce, fields["nc"],
                                    fields["cnonce"], "auth", digest(f"POST:{req.path}"))))
        assert fields["username"] == "viewer" and fields["response"] == expected
        return soap(clock() if operation == "GetSystemDateAndTime" else "<m:GetProfilesResponse/>")

    async with server_for(handle) as server, aiohttp.ClientSession() as session:
        endpoint = server.make_url("/device")
        transport = client.SoapClient(session, endpoint, "viewer", "sample")
        await transport.sync_clock()
        await transport.call(server.make_url("/media"), "GetProfiles")
        assert transport._clock_offset is not None
    assert seen == [("GetSystemDateAndTime", False), ("GetSystemDateAndTime", True),
                    ("GetProfiles", False), ("GetProfiles", True)]


async def test_ws_username_token_clock_uses_monotonic_not_host_wall_clock(monkeypatch):
    seen, nonces = [], []
    wall_clock = [100.0]
    monkeypatch.setattr(client.time, "time", lambda: wall_clock[0])

    async def handle(req):
        envelope = ET.fromstring(await req.read())
        operation = envelope.find(f"{{{client.SOAP}}}Body")[0].tag.split("}")[1]
        security = envelope.find(f".//{{{client.SECURITY}}}UsernameToken")
        seen.append((operation, security is not None))
        if security is None:
            reply = soap("<s:Fault><s:Code><s:Subcode><s:Value>ter:NotAuthorized</s:Value>"
                         "</s:Subcode></s:Code></s:Fault>")
            reply.set_status(400)
            return reply
        assert not req.headers.get("Authorization")
        assert security.findtext(f"{{{client.SECURITY}}}Username") == "viewer<&>"
        nonce = base64.b64decode(security.findtext(f"{{{client.SECURITY}}}Nonce"), validate=True)
        created = security.findtext(f"{{{client.UTILITY}}}Created")
        expected = base64.b64encode(hashlib.sha1(nonce + created.encode() + b"sample").digest()).decode()
        assert security.findtext(f"{{{client.SECURITY}}}Password") == expected
        assert nonce not in nonces
        nonces.append(nonce)
        if operation == "GetSystemDateAndTime":
            return soap(clock())
        assert datetime.fromisoformat(created).timestamp() == pytest.approx(
            datetime(2040, 2, 3, 4, 5, 6, tzinfo=UTC).timestamp(), abs=2)
        return soap("<m:GetProfilesResponse/>")

    async with server_for(handle) as server, aiohttp.ClientSession() as session:
        transport = client.SoapClient(session, server.make_url("/device"), "viewer<&>", "sample")
        await transport.sync_clock()
        wall_clock[0] = 9999999999.0
        await transport.call(server.make_url("/media"), "GetProfiles")
    assert seen == [("GetSystemDateAndTime", False), ("GetSystemDateAndTime", True), ("GetProfiles", True)]


async def test_no_requests_or_credentials_to_foreign_origin_or_redirect():
    forwarded = []

    async def foreign(req):
        forwarded.append(await req.read())
        return soap("<m:GetProfilesResponse/>")

    async with server_for(foreign) as other:
        async def redirect(req):
            return web.Response(status=307, headers={"Location": str(other.make_url("/foreign"))})

        async with server_for(redirect) as source, aiohttp.ClientSession() as session:
            transport = client.SoapClient(session, source.make_url("/device"), "viewer", "sample")
            for target in (other.make_url("/foreign"), source.make_url("/device").with_scheme("https")):
                with pytest.raises(client.ProtocolError, match="endpoint"):
                    await transport.call(target, "GetProfiles")
            with pytest.raises(client.ProtocolError, match="HTTP status"):
                await transport.call(source.make_url("/device"), "GetProfiles")
    assert not forwarded


async def test_https_default_rejects_untrusted_certificate(tmp_path):
    seen = []

    async def handle(req):
        seen.append(req.path)
        return soap("<m:GetProfilesResponse/>")

    app = web.Application()
    app.router.add_post("/device", handle)
    cert, key = ensure_device_certificate(tmp_path, "00:00:5E:00:53:01", "127.0.0.1")
    server = TestServer(app, scheme="https")
    await server.start_server(ssl=build_server_ssl_context(cert, key))
    try:
        async with aiohttp.ClientSession() as session:
            transport = client.SoapClient(session, server.make_url("/device"), "viewer", "sample")
            with pytest.raises(aiohttp.ClientConnectorCertificateError):
                await transport.call(server.make_url("/device"), "GetProfiles")
    finally:
        await server.close()
    assert not seen


@pytest.mark.parametrize("payload", [
    b"<!DOCTYPE root [<!ENTITY x 'bad'>]><root>&x;</root>",
    '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE root><root/>'.encode("utf-16"),
    b"<x>" * 65 + b"</x>" * 65,
    b" " * (client.MAX_XML + 1),
    b'<?xml version="1.0" encoding="invalid-encoding"?><root/>',
])
def test_xml_bounds_and_dtd(payload):
    with pytest.raises(client.ProtocolError):
        client.parse_xml(payload)


async def test_response_stream_bound_namespace_and_call_timeout(monkeypatch):
    monkeypatch.setattr(client, "MAX_XML", 1024)
    mode = ["size"]
    release = asyncio.Event()

    async def handle(req):
        if mode[0] == "size":
            return web.Response(body=b" " * 1025)
        if mode[0] == "namespace":
            return soap('<GetProfilesResponse xmlns="urn:wrong"/>')
        await release.wait()
        return soap("<m:GetProfilesResponse/>")

    async with server_for(handle) as server, aiohttp.ClientSession() as session:
        transport = client.SoapClient(session, server.make_url("/device"), timeout=0.04)
        for case in ("size", "namespace"):
            mode[0] = case
            with pytest.raises(client.ProtocolError):
                await transport.call(transport.endpoint, "GetProfiles")
        mode[0] = "timeout"
        try:
            with pytest.raises(TimeoutError):
                await transport.call(transport.endpoint, "GetProfiles")
        finally:
            release.set()


@pytest.mark.parametrize("scheme,port", [("http", 80), ("https", 443)])
def test_soap_origin_compares_effective_port_not_yarl_url_equality(scheme, port):
    base = client.endpoint_url(f"{scheme}://192.0.2.1/device")
    accepted = client.endpoint_url(f"{scheme}://192.0.2.1:{port}/media", base)
    assert accepted.host == base.host and accepted.port == base.port
    with pytest.raises(client.ProtocolError):
        client.endpoint_url(f"{scheme}://192.0.2.1:{port + 1}/media", base)
