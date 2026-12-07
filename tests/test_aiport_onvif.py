"""Profile discovery and channel selection with real SOAP loopback responses."""

import asyncio
import time
from contextlib import asynccontextmanager
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import pytest
from aiohttp import web
from test_onvif_client import clock, server_for, soap
from test_onvif_discovery import matches

from keystone import aiport_onvif as profiles
from keystone import onvif_client as client
from keystone import onvif_discovery as disco

MAC = "00:00:5E:00:53:01"
PAIRED = "rtsp://viewer:sample@127.0.0.1/main"


def profile(token, width=1920, height=1080, *, source="input-a", crop=(0, 0, 1920, 1080),
            audio=False, codec="H264", fps=25):
    bounds = (f'<t:Bounds x="{crop[0]}" y="{crop[1]}" width="{crop[2]}" height="{crop[3]}"/>'
              if crop else "")
    sound = ("<t:AudioSourceConfiguration><t:SourceToken>mic-a</t:SourceToken></t:AudioSourceConfiguration>"
             "<t:AudioEncoderConfiguration><t:Encoding>AAC</t:Encoding><t:SampleRate>48</t:SampleRate>"
             "</t:AudioEncoderConfiguration>" if audio else "")
    rate = f"<t:RateControl><t:FrameRateLimit>{fps}</t:FrameRateLimit></t:RateControl>" if fps else ""
    return (f'<m:Profiles token="{escape(token)}"><t:VideoSourceConfiguration>'
            f"<t:SourceToken>{source}</t:SourceToken>{bounds}</t:VideoSourceConfiguration>"
            f"<t:VideoEncoderConfiguration><t:Encoding>{codec}</t:Encoding><t:Resolution>"
            f"<t:Width>{width}</t:Width><t:Height>{height}</t:Height></t:Resolution>{rate}"
            f"</t:VideoEncoderConfiguration>{sound}</m:Profiles>")


@asynccontextmanager
async def device(monkeypatch, nodes, uris, *, delay=None, uri_namespace=client.SCHEMA, extra_uri=""):
    async def handle(req):
        envelope = ET.fromstring(await req.read())
        node = envelope.find(f"{{{client.SOAP}}}Body")[0]
        op = node.tag.split("}")[1]
        if delay is not None:
            await delay.wait()
        if op == "GetSystemDateAndTime":
            return soap(clock())
        if op == "GetServices":
            return soap(f"<d:GetServicesResponse><d:Service><d:Namespace>{client.MEDIA}</d:Namespace>"
                        f"<d:XAddr>{req.url}</d:XAddr></d:Service></d:GetServicesResponse>")
        if op == "GetProfiles":
            return soap(f'<m:GetProfilesResponse>{"".join(nodes)}</m:GetProfilesResponse>')
        assert op == "GetStreamUri"
        token = node.findtext(f"{{{client.MEDIA}}}ProfileToken")
        if uris[token] is None:
            return soap("<s:Fault/>")
        return soap(f'<m:GetStreamUriResponse><m:MediaUri><u:Uri xmlns:u="{uri_namespace}">{escape(uris[token])}</u:Uri>{extra_uri}'
                    "</m:MediaUri></m:GetStreamUriResponse>")

    async with server_for(handle) as server:
        async def candidates(host):
            return {disco.DeviceAddress("camera", server.make_url("/device"), frozenset({"00005E005301"}))}

        monkeypatch.setattr(disco, "_device_urls", candidates)
        yield


async def test_multi_input_crop_aspect_audio_and_stable_ties(monkeypatch):
    nodes = [profile("main", audio=True), profile("other", 320, 180, source="input-b", audio=True),
             profile("crop", 640, 360, crop=(10, 0, 1910, 1080), audio=True),
             profile("aspect", 640, 480, audio=True), profile("silent", 640, 360),
             profile("hevc", 640, 360, audio=True, codec="H265"),
             profile("z", 640, 360, audio=True), profile("a&1", 640, 360, audio=True, fps=0),
             profile("mid", 1280, 720, audio=True), profile("equal", audio=True)]
    uris = {"main": "rtsp://127.0.0.1:554/main"} | {token: f"rtsp://127.0.0.1/{token}"
            for token in ("other", "crop", "aspect", "silent", "hevc", "z", "a&1", "mid", "equal")}
    async with device(monkeypatch, nodes, uris):
        result = await profiles.discover_stream_profiles(PAIRED, device_id=MAC)
    assert [p.url for p in result] == [PAIRED, "rtsp://viewer:sample@127.0.0.1/equal",
                                      "rtsp://viewer:sample@127.0.0.1/mid",
                                      "rtsp://viewer:sample@127.0.0.1/a&1",
                                      "rtsp://viewer:sample@127.0.0.1/z"]
    assert result[-2].fps == 0
    assigned = profiles.assign_channel_sources(list(reversed(result)), PAIRED)
    assert assigned["video2"].width == 1280
    assert assigned["video3"].url.endswith("/a&1")
    assert "video1" not in assigned


@pytest.mark.parametrize("case", ["duplicate", "different-input", "empty-source", "missing-paired"])
async def test_ambiguous_or_missing_paired_input_is_unavailable(monkeypatch, case):
    nodes = [profile("main", source="" if case == "empty-source" else "input-a")]
    uris = {"main": "rtsp://127.0.0.1/main"}
    if case in ("duplicate", "different-input"):
        nodes.append(profile("duplicate", source="input-b" if case == "different-input" else "input-a"))
        uris["duplicate"] = uris["main"]
    if case == "missing-paired":
        uris["main"] = "rtsp://127.0.0.1/not-paired"
    async with device(monkeypatch, nodes, uris):
        assert await profiles.discover_stream_profiles(PAIRED, device_id=MAC) is None


@pytest.mark.parametrize("uri", [
    "rtsp://127.0.0.1:8554/low", "rtsps://127.0.0.1/low", "rtsp://192.0.2.1/low",
    "rtsp://foreign:secret@127.0.0.1/low", "rtsp://@127.0.0.1/low", "rtsp://127.0.0.1/low#",
    "rtsp://127.0.0.1/low#fragment", "rtsp://127.0.0.1/low\\bad", " rtsp://127.0.0.1/low",
    "rtsp://127.0.0.1/low ", "rtsp://127.0.0.1/lo\tw", "rtsp://127.0.0.1:0/low",
])
async def test_profile_uri_exact_origin_and_syntax(monkeypatch, uri):
    async with device(monkeypatch, [profile("main"), profile("low", 640, 360)],
                      {"main": "rtsp://127.0.0.1/main", "low": uri}):
        result = await profiles.discover_stream_profiles(PAIRED, device_id=MAC)
    assert [p.url for p in result] == [PAIRED]


async def test_secure_rtsp_never_downgrades_and_default_port_matches(monkeypatch):
    paired = "rtsps://viewer:sample@127.0.0.1/main"
    async with device(monkeypatch, [profile("main"), profile("low", 640, 360)],
                      {"main": "rtsps://127.0.0.1:322/main", "low": "rtsp://127.0.0.1:322/low"}):
        assert [p.url for p in await profiles.discover_stream_profiles(paired, device_id=MAC)] == [paired]


async def test_missing_crop_only_preserves_paired_and_low_paired_can_discover_larger(monkeypatch):
    uris = {"main": "rtsp://127.0.0.1/main", "mid": "rtsp://127.0.0.1/mid"}
    async with device(monkeypatch, [profile("main", 640, 360, crop=None), profile("mid", 1280, 720)], uris):
        assert len(await profiles.discover_stream_profiles(PAIRED, device_id=MAC)) == 1
    async with device(monkeypatch, [profile("main", 640, 360), profile("mid", 1280, 720)], uris):
        result = await profiles.discover_stream_profiles(PAIRED, device_id=MAC)
    assert profiles.assign_channel_sources(result, PAIRED)["video2"].width == 1280
    assert profiles.assign_channel_sources(result, PAIRED)["video3"].url == PAIRED


def test_nominal_limits_smallest_fallback_and_equal_size_paired_tie():
    main = profiles.StreamProfile(PAIRED, 1920, 1080, 25)
    mid = profiles.StreamProfile("rtsp://192.0.2.1/mid", 1280, 720, 15)
    assert profiles.assign_channel_sources([main, mid], PAIRED) == {"video2": mid, "video3": mid}
    equal = profiles.StreamProfile("rtsp://192.0.2.1/equal", 1920, 1080, 25)
    assert profiles.assign_channel_sources([equal, main], PAIRED) == {"video2": main, "video3": main}
    assert profiles.assign_channel_sources([], PAIRED) == {}


async def test_discovery_whole_deadline_and_cancellation(monkeypatch):
    release = asyncio.Event()
    async with device(monkeypatch, [], {}, delay=release):
        try:
            started = time.monotonic()
            assert await profiles.discover_stream_profiles(PAIRED, device_id=MAC, timeout=1, deadline=0.04) is None
            assert time.monotonic() - started < 0.3
            task = asyncio.create_task(profiles.discover_stream_profiles(PAIRED, device_id=MAC))
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()


async def test_failed_profile_uri_read_cannot_hide_ambiguous_input(monkeypatch):
    async with device(monkeypatch, [profile("main"), profile("unreadable")],
                      {"main": "rtsp://127.0.0.1/main", "unreadable": None}):
        assert await profiles.discover_stream_profiles(PAIRED, device_id=MAC) is None


@pytest.mark.parametrize("device_id,identity_status", [("", 501), (MAC, 501), (MAC, 401)])
@pytest.mark.parametrize("namespace", [client.SCHEMA, client.MEDIA])
async def test_anonymous_bridge_standard_probe_no_mac_or_clock(monkeypatch, device_id, identity_status, namespace):
    seen, probes = [], []
    nodes = [profile("main"), profile("low", 640, 360), profile("foreign-input", 320, 180, source="input-b")]

    async def handle(req):
        envelope = ET.fromstring(await req.read())
        assert envelope.find(f".//{{{client.SECURITY}}}Security") is None
        assert "Authorization" not in req.headers
        node = envelope.find(f"{{{client.SOAP}}}Body")[0]
        op = node.tag.split("}")[1]
        seen.append(op)
        if op == "GetNetworkInterfaces":
            return web.Response(status=identity_status, headers={
                "WWW-Authenticate": 'Digest realm="fixture", nonce="one"'})
        if op in ("GetSystemDateAndTime", "GetServices"):
            return web.Response(status=501)
        if op == "GetCapabilities":
            return soap("<d:GetCapabilitiesResponse><d:Capabilities><t:Media>"
                        f"<t:XAddr>{req.url}</t:XAddr></t:Media></d:Capabilities></d:GetCapabilitiesResponse>")
        if op == "GetProfiles":
            contents = "".join(nodes)
            if namespace == client.MEDIA:
                contents = contents.replace("t:", "m:")
            return soap(f'<m:GetProfilesResponse>{contents}</m:GetProfilesResponse>')
        assert op == "GetStreamUri"
        token = node.findtext(f"{{{client.MEDIA}}}ProfileToken")
        path = "main" if token == "ambiguous" else token
        return soap(f'<m:GetStreamUriResponse><m:MediaUri><u:Uri xmlns:u="{namespace}">rtsp://127.0.0.1/{path}</u:Uri>'
                    "</m:MediaUri></m:GetStreamUriResponse>")

    async with server_for(handle) as server:
        class Bridge(asyncio.DatagramProtocol):
            def connection_made(self, transport):
                self.transport = transport

            def datagram_received(self, data, peer):
                probe = ET.fromstring(data)
                types = probe.findtext(f".//{{{disco.WSD}}}Types")
                probes.append(types)
                if types != "dn:NetworkVideoTransmitter" or f'xmlns:dn="{disco.NETWORK}"'.encode() not in data:
                    return
                mid = probe.findtext(f".//{{{client.WSA04}}}MessageID")
                self.transport.sendto(matches(mid, [("bridge", str(server.make_url("/device")), "")]), peer)

        udp, _ = await asyncio.get_running_loop().create_datagram_endpoint(Bridge, local_addr=("127.0.0.1", 0))
        monkeypatch.setattr(disco, "_PORT", udp.get_extra_info("sockname")[1])
        monkeypatch.setattr(disco, "_DISCOVERY_TIME", 0.03)
        try:
            result = await profiles.discover_stream_profiles(PAIRED, device_id=device_id)
            assert [p.url for p in result] == [PAIRED, "rtsp://viewer:sample@127.0.0.1/low"]
            assert [(p.width, p.height, p.fps) for p in result] == [(1920, 1080, 25), (640, 360, 25)]
            nodes.append(profile("ambiguous"))
            assert await profiles.discover_stream_profiles(PAIRED, device_id=device_id) is None
            nodes.pop()
            nodes[0] = profile("main", source="")
            assert await profiles.discover_stream_profiles(PAIRED, device_id=device_id) is None
        finally:
            udp.close()
    assert probes and all(p == "dn:NetworkVideoTransmitter" for p in probes)
    assert "GetSystemDateAndTime" in seen and "GetProfiles" in seen
    assert ("GetNetworkInterfaces" in seen) == bool(device_id)


@pytest.mark.parametrize("namespace", [client.SCHEMA, client.MEDIA, "urn:unrelated"])
async def test_stream_uri_namespace_variants_remain_explicit(monkeypatch, namespace):
    nodes = [profile("main", audio=True), profile("low", 640, 360, audio=True)]
    if namespace == client.MEDIA:
        nodes = [node.replace("t:", "m:") for node in nodes]
    async with device(monkeypatch, nodes,
                      {"main": "rtsp://127.0.0.1/main", "low": "rtsp://127.0.0.1/low"},
                      uri_namespace=namespace):
        result = await profiles.discover_stream_profiles(PAIRED, device_id=MAC)
    if namespace == "urn:unrelated":
        assert result is None
    else:
        assert [p.url for p in result] == [PAIRED, "rtsp://viewer:sample@127.0.0.1/low"]
        assert [(p.width, p.height, p.fps) for p in result] == [(1920, 1080, 25), (640, 360, 25)]


async def test_arbitrary_profile_namespace_is_not_schema_or_media(monkeypatch):
    node = profile("main").replace("t:", "u:").replace(
        '<m:Profiles token=', '<m:Profiles xmlns:u="urn:unrelated" token=')
    async with device(monkeypatch, [node], {"main": "rtsp://127.0.0.1/main"}):
        assert await profiles.discover_stream_profiles(PAIRED, device_id=MAC) is None


@pytest.mark.parametrize("closing,extra", [
    ("</m:Profiles>", "<m:VideoSourceConfiguration><m:SourceToken>input-b</m:SourceToken></m:VideoSourceConfiguration>"),
    ("</t:VideoSourceConfiguration>", "<m:SourceToken>input-b</m:SourceToken>"),
    ("</t:VideoSourceConfiguration>", '<m:Bounds x="1" y="0" width="1919" height="1080"/>'),
    ("</t:Resolution>", "<m:Width>640</m:Width>"),
    ("</t:AudioSourceConfiguration>", "<m:SourceToken>mic-b</m:SourceToken>"),
])
async def test_duplicate_media_and_schema_profile_fields_fail_closed(monkeypatch, closing, extra):
    node = profile("main", audio=True).replace(closing, extra + closing)
    async with device(monkeypatch, [node], {"main": "rtsp://127.0.0.1/main"}):
        assert await profiles.discover_stream_profiles(PAIRED, device_id=MAC) is None


async def test_duplicate_media_and_schema_uris_fail_closed(monkeypatch):
    async with device(monkeypatch, [profile("main")], {"main": "rtsp://127.0.0.1/main"},
                      extra_uri="<m:Uri>rtsp://127.0.0.1/other</m:Uri>"):
        assert await profiles.discover_stream_profiles(PAIRED, device_id=MAC) is None
