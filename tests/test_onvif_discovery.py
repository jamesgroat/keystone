"""Identity gating and correlated WS-Discovery on actual loopback UDP/HTTP."""

import asyncio
from contextlib import AsyncExitStack
from xml.etree import ElementTree as ET

import aiohttp
import pytest
from aiohttp import web
from test_onvif_client import clock, server_for, soap
from yarl import URL

from keystone import onvif_client as client
from keystone import onvif_discovery as disco

MAC = "00:00:5E:00:53:01"


def matches(mid, entries):
    parts = []
    for epr, urls, mac in entries:
        scope = f"onvif://www.onvif.org/MacAddress/{mac}" if mac else "onvif://www.onvif.org/name/Video"
        parts.append(f"<d:ProbeMatch><a:EndpointReference><a:Address>{epr}</a:Address></a:EndpointReference>"
                     f"<d:Scopes>{scope}</d:Scopes><d:XAddrs>{urls}</d:XAddrs></d:ProbeMatch>")
    return (f'<s:Envelope xmlns:s="{client.SOAP}" xmlns:d="{disco.WSD}" xmlns:a="{client.WSA04}">'
            f"<s:Header><a:Action>{disco.WSD}/ProbeMatches</a:Action><a:RelatesTo>{mid}</a:RelatesTo></s:Header>"
            f'<s:Body><d:ProbeMatches>{"".join(parts)}</d:ProbeMatches></s:Body></s:Envelope>').encode()


async def test_udp_sender_and_relates_to_and_foreign_xaddrs(monkeypatch):
    foreign = None

    class Responder(asyncio.DatagramProtocol):
        def connection_made(self, transport):
            self.transport = transport

        def datagram_received(self, data, peer):
            mid = ET.fromstring(data).findtext(f".//{{{client.WSA04}}}MessageID")
            foreign.sendto(matches(mid, [("wrong-sender", "http://127.0.0.1/device", MAC)]), peer)
            self.transport.sendto(matches("unrelated", [("wrong-mid", "http://127.0.0.1/device", MAC)]), peer)
            self.transport.sendto(matches(mid, [("camera", "http://127.0.0.1/device http://192.0.2.1/foreign", MAC)]), peer)

    loop = asyncio.get_running_loop()
    foreign, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, local_addr=("127.0.0.1", 0))
    udp, _ = await loop.create_datagram_endpoint(Responder, local_addr=("127.0.0.1", 0))
    monkeypatch.setattr(disco, "_PORT", udp.get_extra_info("sockname")[1])
    monkeypatch.setattr(disco, "_DISCOVERY_TIME", 0.05)
    try:
        assert await disco._device_urls("127.0.0.1") == {
            disco.DeviceAddress("camera", URL("http://127.0.0.1/device"), frozenset({"00005E005301"}))}
    finally:
        udp.close()
        foreign.close()


@pytest.mark.parametrize("protected", [False, True])
async def test_anonymous_interfaces_before_stream_login(monkeypatch, protected):
    seen = []

    async def handle(req):
        envelope = ET.fromstring(await req.read())
        op = envelope.find(f"{{{client.SOAP}}}Body")[0].tag.split("}")[1]
        token = envelope.find(f".//{{{client.SECURITY}}}Security")
        seen.append(op)
        assert not req.headers.get("Authorization") and token is None
        if op == "GetNetworkInterfaces":
            if protected:
                return web.Response(status=401, headers={"WWW-Authenticate": 'Digest realm="fixture", nonce="one"'})
            return soap(f"<d:GetNetworkInterfacesResponse><d:NetworkInterfaces><t:Info>"
                        f"<t:HwAddress>{MAC}</t:HwAddress></t:Info></d:NetworkInterfaces></d:GetNetworkInterfacesResponse>")
        if op == "GetSystemDateAndTime":
            return soap(clock())
        assert op == "GetServices"
        return soap(f"<d:GetServicesResponse><d:Service><d:Namespace>{client.MEDIA}</d:Namespace>"
                    f"<d:XAddr>{req.url}</d:XAddr></d:Service></d:GetServicesResponse>")

    async with server_for(handle) as server, aiohttp.ClientSession() as session:
        async def candidates(host):
            return {disco.DeviceAddress("camera", server.make_url("/device"), frozenset())}

        monkeypatch.setattr(disco, "_device_urls", candidates)
        stream = URL("rtsp://viewer:sample@127.0.0.1/live")
        transport, media = await disco.discover_media(session, stream, MAC)
        assert media == server.make_url("/device")
        assert seen == ["GetNetworkInterfaces", "GetSystemDateAndTime", "GetServices"]
        assert transport.username == ("" if protected else "viewer")
        assert transport.password == ("" if protected else "sample")


async def test_ambiguous_scopes_and_foreign_media_never_receive_credentials(monkeypatch):
    forwarded = []
    mode = ["ambiguous"]

    async def foreign(req):
        forwarded.append(await req.read())
        return soap("<m:GetProfilesResponse/>")

    async with AsyncExitStack() as stack:
        other = await stack.enter_async_context(server_for(foreign))

        async def handle(req):
            envelope = ET.fromstring(await req.read())
            op = envelope.find(f"{{{client.SOAP}}}Body")[0].tag.split("}")[1]
            if op == "GetSystemDateAndTime":
                return soap(clock())
            return soap(f"<d:GetServicesResponse><d:Service><d:Namespace>{client.MEDIA}</d:Namespace>"
                        f"<d:XAddr>{other.make_url('/media')}</d:XAddr></d:Service></d:GetServicesResponse>")

        source = await stack.enter_async_context(server_for(handle))
        session = await stack.enter_async_context(aiohttp.ClientSession())

        async def candidates(host):
            entries = {disco.DeviceAddress("one", source.make_url("/device"), frozenset({"00005E005301"}))}
            if mode[0] == "ambiguous":
                entries.add(disco.DeviceAddress("two", other.make_url("/device"), frozenset({"00005E005301"})))
            return entries

        monkeypatch.setattr(disco, "_device_urls", candidates)
        stream = URL("rtsp://viewer:sample@127.0.0.1/live")
        with pytest.raises(client.ProtocolError, match="ambiguous"):
            await disco.discover_media(session, stream, MAC)
        mode[0] = "foreign"
        with pytest.raises(client.ProtocolError, match="endpoint"):
            await disco.discover_media(session, stream, MAC)
    assert not forwarded


async def test_unverified_multiple_eprs_fail_before_anonymous_service_reads(monkeypatch):
    async def candidates(host):
        return {disco.DeviceAddress(epr, URL("http://127.0.0.1/device"), frozenset())
                for epr in ("one", "two")}

    monkeypatch.setattr(disco, "_device_urls", candidates)
    async with aiohttp.ClientSession() as session:
        with pytest.raises(client.ProtocolError, match="ambiguous"):
            await disco.discover_media(session, URL("rtsp://viewer:sample@127.0.0.1/main"), "")


async def test_verified_digest_services_do_not_require_camera_clock(monkeypatch):
    seen = []

    async def handle(req):
        envelope = ET.fromstring(await req.read())
        assert envelope.find(f".//{{{client.SECURITY}}}Security") is None
        op = envelope.find(f"{{{client.SOAP}}}Body")[0].tag.split("}")[1]
        authorization = req.headers.get("Authorization", "")
        seen.append((op, bool(authorization)))
        if op == "GetSystemDateAndTime":
            return web.Response(status=501)
        if not authorization.startswith("Digest "):
            return web.Response(status=401, headers={"WWW-Authenticate": (
                'Digest realm="fixture", nonce="one", algorithm=SHA-256, qop="auth"')})
        if op == "GetServices":
            return soap(f"<d:GetServicesResponse><d:Service><d:Namespace>{client.MEDIA}</d:Namespace>"
                        f"<d:XAddr>{req.url}</d:XAddr></d:Service></d:GetServicesResponse>")
        assert op == "GetProfiles"
        return soap("<m:GetProfilesResponse/>")

    async with server_for(handle) as server, aiohttp.ClientSession() as session:
        async def candidates(host):
            return {disco.DeviceAddress("one", server.make_url("/device"), frozenset({"00005E005301"}))}

        monkeypatch.setattr(disco, "_device_urls", candidates)
        transport, media = await disco.discover_media(session, URL("rtsp://viewer:sample@127.0.0.1/main"), MAC)
        await transport.call(media, "GetProfiles")
        assert transport._clock_offset is None
    assert seen == [("GetSystemDateAndTime", False), ("GetServices", False), ("GetServices", True),
                    ("GetProfiles", False), ("GetProfiles", True)]
