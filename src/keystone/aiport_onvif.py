"""Read-only, bounded discovery of alternate streams for one paired input.

SOAP/WS-Discovery primitives derive from Anton Petrov's Keystone PR #127
(14c4a1b); this module deliberately imports no events or motion behavior.
"""

from __future__ import annotations

import asyncio
import ipaddress
from dataclasses import dataclass
from urllib.parse import urlsplit
from xml.dom.minidom import Element
from xml.sax.saxutils import escape

import aiohttp
from yarl import URL

from .onvif_client import MEDIA, SCHEMA, ProtocolError, children, text
from .onvif_discovery import discover_media

_MAX_PROFILES = 32
CHANNEL_LIMITS = {"video2": (1280, 720), "video3": (640, 360)}


@dataclass(frozen=True)
class StreamProfile:
    url: str
    width: int
    height: int
    fps: int


def _stream_url(value: str, *, paired: bool = False) -> URL:
    try:
        if (not value or "\\" in value or "#" in value
                or any(c.isspace() or ord(c) < 32 for c in value)
                or (not paired and "@" in urlsplit(value).netloc)):
            raise ValueError
        url = URL(value, encoded=True)
        if url.scheme not in ("rtsp", "rtsps") or not url.host or "%" in url.host or url.port == 0:
            raise ValueError
        ipaddress.ip_address(url.host)
        return url
    except ValueError:
        raise ProtocolError("Invalid RTSP profile URL") from None


def _origin(url: URL) -> tuple[str, str, int]:
    return url.scheme, url.host, url.port or (554 if url.scheme == "rtsp" else 322)


def _uri_key(url: URL) -> tuple:
    return _origin(url), url.raw_path, url.raw_query_string


@dataclass(frozen=True)
class _Profile:
    token: str
    source: str
    bounds: tuple[int, ...] | None
    audio: tuple[str, ...] | None
    encoding: str
    stream: StreamProfile


def _positive(node: Element | None) -> int:
    try:
        value = int(text(node))
        return value if value > 0 else 0
    except ValueError:
        return 0


def _media_field(node: Element | None, name: str) -> Element | None:
    # node-soap bridges qualify schema-derived fields with the Media WSDL namespace.
    fields = list(children(node, name, SCHEMA, MEDIA))
    if len(fields) > 1:
        raise ProtocolError("Ambiguous ONVIF media field")
    return fields[0] if fields else None


def _profile(node: Element, url: str) -> _Profile:
    video = _media_field(node, "VideoEncoderConfiguration")
    source = _media_field(node, "VideoSourceConfiguration")
    resolution = _media_field(video, "Resolution")
    bounds_node = _media_field(source, "Bounds")
    bounds = None
    if bounds_node is not None:
        try:
            values = tuple(int(bounds_node.getAttribute(k)) for k in ("x", "y", "width", "height"))
            if values[0] >= 0 and values[1] >= 0 and values[2] > 0 and values[3] > 0:
                bounds = values
        except ValueError:
            pass
    audio_source = _media_field(node, "AudioSourceConfiguration")
    audio_encoder = _media_field(node, "AudioEncoderConfiguration")
    audio = None
    if audio_source is not None or audio_encoder is not None:
        audio = (text(_media_field(audio_source, "SourceToken")),
                 text(_media_field(audio_encoder, "Encoding")),
                 text(_media_field(audio_encoder, "SampleRate")))
    return _Profile(
        node.getAttribute("token"), text(_media_field(source, "SourceToken")),
        bounds, audio, text(_media_field(video, "Encoding")),
        StreamProfile(url, _positive(_media_field(resolution, "Width")),
                      _positive(_media_field(resolution, "Height")),
                      _positive(_media_field(_media_field(video, "RateControl"), "FrameRateLimit"))),
    )


def _compatible(candidate: _Profile, paired: _Profile) -> bool:
    p, c = paired.stream, candidate.stream
    return (candidate.source == paired.source
            and paired.bounds is not None and candidate.bounds == paired.bounds
            and c.width > 0 and c.height > 0 and candidate.encoding == "H264"
            and c.width * p.height == p.width * c.height
            and (paired.audio is None or (all(paired.audio) and candidate.audio == paired.audio)))


async def discover_stream_profiles(stream_url: str, *, device_id: str, timeout: float = 2.0,
                                   deadline: float = 5.0) -> list[StreamProfile] | None:
    """Return compatible profiles or None; timeout/deadline are relative seconds.

    Only literal IPs, Media1 and H.264 are supported. A unique paired URI and SourceToken
    are mandatory. Missing crop/audio evidence excludes alternatives. Returned
    alternatives inherit the paired login only after exact RTSP-origin validation.
    The caller must separately guard actual RTSP connections against redirects.
    """
    if timeout <= 0 or deadline <= 0:
        return None
    try:
        stream = _stream_url(stream_url, paired=True)
        async with asyncio.timeout(deadline), aiohttp.ClientSession(
            auto_decompress=False, trust_env=False, cookie_jar=aiohttp.DummyCookieJar(),
        ) as session:
            client, media = await discover_media(session, stream, device_id, timeout=timeout)
            response = await client.call(media, "GetProfiles")
            nodes = list(children(response, "Profiles", MEDIA))
            tokens = [node.getAttribute("token") for node in nodes]
            if not nodes or len(nodes) > _MAX_PROFILES or "" in tokens or len(set(tokens)) != len(tokens):
                return None
            profiles = []
            for node in nodes:
                fields = ("<trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream>"
                          "<tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup>"
                          f"<trt:ProfileToken>{escape(node.getAttribute('token'))}</trt:ProfileToken>")
                # A failed URI read might hide a second paired match: fail closed.
                reply = await client.call(media, "GetStreamUri", fields)
                media_uris = list(children(reply, "MediaUri", MEDIA))
                if len(media_uris) != 1:
                    raise ProtocolError("Missing or ambiguous media URI")
                value = text(_media_field(media_uris[0], "Uri"), strip=False)
                try:
                    uri = _stream_url(value)
                    if _origin(uri) != _origin(stream):
                        continue
                except ProtocolError:
                    continue
                # The exact paired URL remains authoritative, including credentials.
                url = (stream_url if _uri_key(uri) == _uri_key(stream) else
                       str(uri.with_user(stream.user).with_password(stream.password)))
                profiles.append(_profile(node, url))
            matched = [p for p in profiles if p.stream.url == stream_url]
            if len(matched) != 1 or not matched[0].source:
                return None
            paired = matched[0]
            if not paired.stream.width or not paired.stream.height or paired.encoding != "H264":
                return None
            eligible = [p for p in profiles if p is paired or _compatible(p, paired)]
            eligible.sort(key=lambda p: (-p.stream.width * p.stream.height, p is not paired,
                                         p.token, p.stream.url))
            return [p.stream for p in eligible]
    except (aiohttp.ClientError, OSError, ProtocolError, TimeoutError):
        return None


def assign_channel_sources(profiles: list[StreamProfile], stream_url: str) -> dict[str, StreamProfile]:
    """Largest profile fitting each nominal channel size, else the smallest.

    High stays paired. Equal-size ties favor paired, then stable URL order.
    """
    if not profiles:
        return {}
    ordered = sorted(profiles, key=lambda p: (-p.width * p.height, p.url != stream_url, p.url))
    smallest_area = ordered[-1].width * ordered[-1].height
    smallest = next(p for p in ordered if p.width * p.height == smallest_area)
    return {channel: next((p for p in ordered if p.width <= width and p.height <= height), smallest)
            for channel, (width, height) in CHANNEL_LIMITS.items()}
