"""FLV v1 + AMF0 onClockSync relay for UniFi Protect AI Port video ingest (:7550)."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
import re
import ssl
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import BinaryIO
from urllib.parse import parse_qs, urlsplit

from .aiport_camera_clock import CameraClock
from .tls import cert_fingerprint_sha256, normalize_fingerprint

LOG = logging.getLogger(__name__)

_CRED_URL_RE = re.compile(
    r"((?:rtsp|rtsps|http|https|ws|wss)://[^:\s/@]+:)[^@\s/]+(@)",
    re.IGNORECASE,
)
_RTSP_URL_RE = re.compile(
    r"(rtsps?://)(?:[^@\s/]+@)?(\[[^\]]+\](?::\d+)?|[^/\s:'\"]+(?::\d+)?)(/[^\s'\"]*?)?(?=(?::\s|\s|['\",]|$))",
    re.IGNORECASE,
)
_TOKEN_QS_RE = re.compile(r"([?&]token=)[^&\s'\"]+", re.IGNORECASE)
_HEX_ADDR_RE = re.compile(r"0x[0-9a-f]+", re.IGNORECASE)
_OUTAGE_WARN_INTERVAL_SECONDS = 300.0
_STDERR_DRAIN_TIMEOUT = 0.2
_CLOCK_STARTUP_ERROR = re.compile(r"\b(?:prft|mp4)\b|unrecognized option|option .*not found", re.IGNORECASE)
_LOCAL_QUEUE_BYTES = 8 * 1024 * 1024


def redact_credentials(text: str) -> str:
    """Redact user:password@ credentials and ?token= values before logging or storing errors."""
    return _TOKEN_QS_RE.sub(r"\1***", _CRED_URL_RE.sub(r"\1***\2", text))


def redact_stream_urls(text: str, *, stream_url: str = "") -> str:
    """Redact credentials, path-embedded keys (e.g. rebroadcast URLs), and tokens from RTSP URLs."""
    if stream_url and stream_url in text:
        parsed = urlsplit(stream_url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port else ""
        replacement = (
            f"{parsed.scheme}://{host}{port}/***" if parsed.scheme and host else "<rtsp-url>"
        )
        text = text.replace(stream_url, replacement)

    def _mask(match: re.Match[str]) -> str:
        scheme, host, path = match.group(1), match.group(2), match.group(3)
        return f"{scheme}{host}/***" if path else f"{scheme}{host}"

    return redact_credentials(_RTSP_URL_RE.sub(_mask, text))

_FLV_TAG_HEADER = struct.Struct(">B3s3sB3s")
_FLV_AUDIO = 0x08
_FLV_VIDEO = 0x09
_FLV_SCRIPT = 0x12
_FLV_AVC_CODEC_TAG = 7
_STRIPPED_AVC_NAL_TYPES = frozenset({6, 9})  # SEI and AUD
_FLV_AVC_TAG_REJECTION = f"Tag [{_FLV_AVC_CODEC_TAG}][0][0][0] incompatible with output codec id"
# The relay maps video first, so the optional audio output is 0:1.
_AUDIO_OUTPUT_INIT_ERROR_RE = re.compile(
    r"^Error initializing output stream 0:1\b"
    r"|^\[aost#0:1(?:/|\s).*?Error (?:initializing output stream|while opening encoder)\b"
)


async def terminate_process(
    proc: asyncio.subprocess.Process | None, *, timeout: float = 2.0
) -> None:
    """Reliably terminate and reap an async subprocess even during task cancellation."""
    if proc is None or proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.shield(asyncio.wait_for(proc.wait(), timeout=timeout))
    except (TimeoutError, asyncio.CancelledError):
        pass
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(TimeoutError, asyncio.CancelledError, ProcessLookupError):
            await asyncio.shield(asyncio.wait_for(proc.wait(), timeout=2.0))


def _amf0_key(name: str) -> bytes:
    raw = name.encode("utf-8")
    return struct.pack(">H", len(raw)) + raw


def _amf0_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return b"\x02" + struct.pack(">H", len(raw)) + raw


def _amf0_number(value: float) -> bytes:
    return b"\x00" + struct.pack(">d", float(value))


def encode_amf0_object(mapping: dict[str, float | str]) -> bytes:
    """Encode a flat dict of floats/strings as an AMF0 Object (0x03 ... 0x000009)."""
    parts = [b"\x03"]
    for key, val in mapping.items():
        parts.append(_amf0_key(key))
        if isinstance(val, str):
            parts.append(_amf0_string(val))
        else:
            parts.append(_amf0_number(val))
    parts.append(b"\x00\x00\x09")
    return b"".join(parts)


_EXTENDED_TRAILER = struct.Struct(">IIq")


class _AudioHeaderError(Exception):
    """FFmpeg stalled or exited before writing an FLV header with audio enabled."""


class _TranscodeSwitch(Exception):
    """Protect rejected the camera's codec; reconnect with a VA-API H.264 encode."""


class _ClockProbeStartupError(Exception):
    """FFmpeg could not initialize its optional MP4 clock probe."""


def build_extended_trailer(dts_ms: int, *, clockrate: int = 1000, cts: int = 0) -> bytes:
    """Build UniFi Protect extendedFlv 16-byte tag trailer (clockrate, cts, dts)."""
    return _EXTENDED_TRAILER.pack(clockrate, cts, max(0, int(dts_ms)))


def build_flv_tag(
    tag_type: int,
    payload: bytes,
    timestamp_ms: int,
    *,
    extended: bool = True,
) -> bytes:
    """Wrap a payload into an FLV v1 (or Protect extendedFlv) tag."""
    ts = max(0, int(timestamp_ms)) & 0xFFFFFFFF
    size = len(payload)
    header = bytes(
        [
            tag_type & 0xFF,
            (size >> 16) & 0xFF,
            (size >> 8) & 0xFF,
            size & 0xFF,
            (ts >> 16) & 0xFF,
            (ts >> 8) & 0xFF,
            ts & 0xFF,
            (ts >> 24) & 0xFF,
            0,
            0,
            0,
        ]
    )
    prev_size = struct.pack(">I", 11 + size)
    if extended:
        return header + payload + prev_size + build_extended_trailer(timestamp_ms)
    return header + payload + prev_size


def build_clock_sync_tag(stream_clock_ms: int, wall_clock_ms: int) -> bytes:
    """Build Protect ms (:7550) onClockSync AMF0 script data tag."""
    payload = _amf0_string("onClockSync") + encode_amf0_object(
        {
            "streamClock": float(stream_clock_ms),
            "streamClockBase": 0.0,
            "wallClock": float(wall_clock_ms),
        }
    )
    return build_flv_tag(_FLV_SCRIPT, payload, stream_clock_ms)


def parse_flv_destination(destination: str) -> tuple[str, int, bool]:
    """Parse Protect ChangeVideoSettings destination tcp://host:port?... -> (host, port, encrypted)."""
    parsed = urlsplit(destination)
    if parsed.scheme not in {"tcp", "tls"} or not parsed.hostname or not parsed.port:
        raise ValueError(f"Unsupported FLV destination: {destination!r}")
    qs = parse_qs(parsed.query)
    encrypted = parsed.scheme == "tls" or (qs.get("encrypted", ["false"])[0].lower() == "true")
    return parsed.hostname, parsed.port, encrypted


def normalize_avc_sequence_header(data: bytes) -> bytes:
    """Canonicalize FLV AVC sequence headers to single-SPS / single-PPS for Protect ms.

    Protect's EvoStream ``InitializeRTMPVideoCapabilities`` assumes exactly 1 SPS and
    1 PPS in ``AVCDecoderConfigurationRecord``; cameras or relays (e.g. Scrypted Nest)
    that emit duplicate SPS/PPS entries or trailing profile-extension bytes cause it to
    misread the PPS length and drop the ingest connection.
    """
    if len(data) < 13 or data[0] != 0x17 or data[1] != 0x00 or data[5] != 0x01:
        return data
    pos = 10
    num_sps = data[pos] & 0x1F
    pos += 1
    if num_sps < 1:
        return data
    sps_list: list[bytes] = []
    for _ in range(num_sps):
        if pos + 2 > len(data):
            return data
        sps_len = (data[pos] << 8) | data[pos + 1]
        pos += 2
        if pos + sps_len > len(data):
            return data
        sps_list.append(data[pos : pos + sps_len])
        pos += sps_len
    if pos >= len(data):
        return data
    num_pps = data[pos]
    pos += 1
    if num_pps < 1:
        return data
    pps_list: list[bytes] = []
    for _ in range(num_pps):
        if pos + 2 > len(data):
            return data
        pps_len = (data[pos] << 8) | data[pos + 1]
        pos += 2
        if pos + pps_len > len(data):
            return data
        pps_list.append(data[pos : pos + pps_len])
        pos += pps_len
    if num_sps == 1 and num_pps == 1 and pos == len(data):
        return data
    sps0 = sps_list[0]
    pps0 = pps_list[0]
    return (
        data[:10]
        + b"\xe1"
        + struct.pack(">H", len(sps0))
        + sps0
        + b"\x01"
        + struct.pack(">H", len(pps0))
        + pps0
    )


def strip_avc_aux_nalus(data: bytes, *, nal_length_size: int = 4) -> bytes | None:
    """Remove SEI and AUD from an FLV AVC NALU payload for Protect live view.

    Preserve the FLV video header and all other length-prefixed NAL units verbatim.
    Return the original payload for clean or malformed data, or None when only
    SEI and AUD were present.
    """
    if (
        len(data) < 5
        or data[0] & 0x0F != _FLV_AVC_CODEC_TAG
        or data[1] != 0x01
        or nal_length_size not in (1, 2, 3, 4)
    ):
        return data

    pos = keep_from = 5
    kept: list[bytes] | None = None
    while pos < len(data):
        nal_start = pos + nal_length_size
        if nal_start > len(data):
            return data
        nal_len = int.from_bytes(data[pos:nal_start], "big")
        nal_end = nal_start + nal_len
        if not nal_len or nal_end > len(data):
            return data
        if data[nal_start] & 0x1F in _STRIPPED_AVC_NAL_TYPES:
            if kept is None:
                kept = []
            if keep_from < pos:
                kept.append(data[keep_from:pos])
            keep_from = nal_end
        pos = nal_end

    if kept is None:
        return data
    if keep_from < pos:
        kept.append(data[keep_from:pos])
    return data[:5] + b"".join(kept) if kept else None


def _update_gop_cache(
    tags: list[tuple[int, bytes]],
    total_bytes: int,
    ts_ms: int,
    wire: bytes,
    *,
    is_keyframe: bool,
) -> tuple[list[tuple[int, bytes]], int]:
    if is_keyframe:
        return [(ts_ms, wire)], len(wire)
    if not tags:
        return tags, total_bytes
    if total_bytes + len(wire) <= MAX_GOP_CACHE_BYTES:
        tags.append((ts_ms, wire))
        return tags, total_bytes + len(wire)
    # Drop truncated GOP so late joiners wait for the next clean IDR keyframe.
    return [], 0


_STREAM_NAME_PLACEHOLDER = "__KEYSTONE_STREAM__"
MAX_GOP_CACHE_BYTES = 4 * 1024 * 1024  # Cap cached current GOP for instant mid-stream channel joins
MAX_SINK_WRITE_BUFFER = 2 * 1024 * 1024  # Drop a stalled sink before it can backpressure other channels
DEFAULT_AUDIO_HEADER_TIMEOUT = 15.0  # Tolerates slow Scrypted/WebRTC cold-boot audio startup
DEFAULT_VIDEO_HEADER_TIMEOUT = 15.0
DEFAULT_AUDIO_RETRY_COOLDOWN = 60.0  # Retry audio on reconnect after a transient startup timeout
DEFAULT_AUDIO_RETRY_MAX_COOLDOWN = 300.0


def _rewrite_metadata_stream_name(data: bytes, stream_name: str) -> bytes:
    """Ensure onMetaData carries exact camelCase 'streamName' set to ``stream_name``."""
    encoded = stream_name.encode("utf-8")
    replacement = b"\x00\x0astreamName\x02" + struct.pack(">H", len(encoded)) + encoded
    for needle in (b"\x00\x0astreamname\x02", b"\x00\x0astreamName\x02"):
        idx = data.find(needle)
        if idx == -1:
            continue
        val_len_pos = idx + len(needle)
        if val_len_pos + 2 > len(data):
            continue
        old_len = struct.unpack(">H", data[val_len_pos : val_len_pos + 2])[0]
        end = val_len_pos + 2 + old_len
        if end <= len(data):
            return data[:idx] + replacement + data[end:]
    return _amf0_string("onMetaData") + encode_amf0_object({"streamName": stream_name})


@dataclass
class _FlvChannelSink:
    """Independent Protect :7550 TCP sink sharing one camera's RTSP -> FLV feed."""

    channel: str
    destination: str
    stream_name: str
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    initialized: bool = False
    last_sync_mono: float = 0.0
    bytes_sent: int = 0
    next_connect_mono: float = 0.0
    backoff: float = 1.0
    stalled_since_mono: float = 0.0
    connect_task: asyncio.Task[None] | None = None
    closed: bool = False


def _local_header(tag_type: int | None) -> bytes:
    flags = 0x05 if tag_type is None else (0x01 if tag_type == _FLV_VIDEO else 0x04)
    return b"FLV\x01" + bytes([flags]) + b"\0\0\0\x09\0\0\0\0"


class LocalFlvSubscription:
    """A bounded FLV input for one local decoder; tag_type=None selects both tracks."""

    def __init__(self, relay: FlvStreamRelay, tag_type: int | None) -> None:
        self._relay = relay
        self.tag_type = tag_type
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=256)
        self._queued_bytes = 0
        self._stdin: asyncio.StreamWriter | None = None
        self.initialized = False
        self.closed = False
        self.source_ended = False
        self.camera_clock: CameraClock | None = None

    def push(self, data: bytes) -> None:
        if self.closed:
            return
        if self._queued_bytes + len(data) > _LOCAL_QUEUE_BYTES or self._queue.full():
            self.close(source_ended=True)
            return
        self._queue.put_nowait(data)
        self._queued_bytes += len(data)

    async def read(self) -> bytes | None:
        if self.closed:
            return None
        data = await self._queue.get()
        if data is not None:
            self._queued_bytes -= len(data)
        return data

    async def feed(self, stdin: asyncio.StreamWriter) -> None:
        self._stdin = stdin
        try:
            while (data := await self.read()) is not None:
                stdin.write(data)
                await stdin.drain()
        except (ConnectionError, OSError):
            pass  # The decoder closed its input.
        finally:
            self.close()
            stdin.close()
            self._stdin = None

    def close(self, *, source_ended: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        self.source_ended = source_ended
        self._relay._local_subscribers.discard(self)
        while not self._queue.empty():
            self._queue.get_nowait()
        self._queued_bytes = 0
        self._queue.put_nowait(None)
        if self._stdin is not None and not self._stdin.is_closing():
            # Wake even a feeder blocked on drain() by a stalled decoder.
            transport = self._stdin.transport
            if transport is not None:
                transport.abort()


class FlvStreamRelay:
    """Zero-video-transcode RTSP -> multi-channel extendedFlv TCP fan-out with onClockSync.

    A single ``ffmpeg`` process reads the camera's RTSP stream once and fans out the FLV byte
    stream to every active Protect ingest channel (``video1`` High/recording, ``video2``
    Medium/live-view, ``video3`` Low) concurrently. Each sink receives its own AMF0
    ``onMetaData`` ``streamName``, cached AVC/AAC sequence headers, ``onClockSync``, and the
    current GOP starting at the latest IDR keyframe so mid-stream joins open immediately without
    interrupting recording.
    """

    def __init__(
        self,
        *,
        ffmpeg_path: str,
        device_id: str,
        rtsp_url: str,
        destination: str = "",
        stream_name: str = "",
        channel: str = "video1",
        include_audio: bool = True,
        audio_header_timeout: float = DEFAULT_AUDIO_HEADER_TIMEOUT,
        video_header_timeout: float = DEFAULT_VIDEO_HEADER_TIMEOUT,
        audio_retry_cooldown: float = DEFAULT_AUDIO_RETRY_COOLDOWN,
        audio_retry_max_cooldown: float = DEFAULT_AUDIO_RETRY_MAX_COOLDOWN,
        client_ssl_context: ssl.SSLContext | None = None,
        expected_fingerprint: str | None = None,
        clock_offset_ms: Callable[[], int] | None = None,
        camera_clock: bool = False,
        local_consumers_wanted: Callable[[], bool] | None = None,
        transcode_vaapi_device: str = "",
    ) -> None:
        self.ffmpeg_path = ffmpeg_path
        # VA-API render node used to re-encode a non-H.264 (e.g. H.265) source as H.264.
        self.transcode_vaapi_device = transcode_vaapi_device
        self.transcoding = False
        self._transcode_verified = False  # True once a re-encoded stream has reached Protect
        self.device_id = device_id
        self.rtsp_url = rtsp_url
        self.destination = destination
        self.stream_name = stream_name
        self.include_audio = include_audio
        self._use_audio = include_audio
        self.audio_header_timeout = max(0.05, float(audio_header_timeout))
        self.video_header_timeout = max(0.05, float(video_header_timeout))
        self.audio_retry_cooldown = max(0.0, float(audio_retry_cooldown))
        self.audio_retry_max_cooldown = max(
            self.audio_retry_cooldown, float(audio_retry_max_cooldown)
        )
        self._audio_header_failures = 0
        self._next_audio_retry_mono = 0.0
        self.client_ssl_context = client_ssl_context
        self.expected_fingerprint = (
            normalize_fingerprint(expected_fingerprint) if expected_fingerprint else None
        )
        self._clock_offset_ms = clock_offset_ms or (lambda: 0)
        self._local_consumers_wanted = local_consumers_wanted or (lambda: False)
        self._local_subscribers: set[LocalFlvSubscription] = set()
        self._avc_sequence: bytes | None = None
        self._aac_sequence: bytes | None = None
        self._keyframe: tuple[int, bytes] | None = None
        self._keyframe_at = 0.0
        self._gop: list[tuple[int, bytes]] = []
        self._media_changed = asyncio.Event()
        self._snapshot_waiters = 0
        self._camera_clock_enabled = camera_clock
        self._camera_clock: CameraClock | None = None
        self._clock_retry_at = 0.0
        self._clock_backoff = 1.0
        self._clock_startup_failed = False
        self.avc_incompatible = False

        self._sinks: dict[str, _FlvChannelSink] = {}
        if destination:
            self._sinks[channel] = _FlvChannelSink(
                channel=channel,
                destination=destination,
                stream_name=stream_name or f"{device_id}_0",
            )

        self._task: asyncio.Task[None] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._stopped = False
        self._stopping = False
        self._stream_established = False
        self._last_stderr = ""
        self._consecutive_failures = 0

        self.running = False
        self.last_stream_clock_ms = 0
        self.last_wall_clock_ms = 0
        self.bytes_sent = 0
        self.restarts = 0
        self.last_error: str | None = None

    def _refresh_primary_attrs(self) -> None:
        sink = self._sinks.get("video1") or next(iter(self._sinks.values()), None)
        self.destination = sink.destination if sink is not None else ""
        self.stream_name = sink.stream_name if sink is not None else ""

    @property
    def active_channels(self) -> list[str]:
        return list(self._sinks.keys())

    @property
    def audio_active(self) -> bool:
        return bool(self._use_audio)

    @property
    def has_local_consumers(self) -> bool:
        return bool(self._local_subscribers or self._snapshot_waiters or self._local_consumers_wanted())

    def subscribe_local(self, *, video: bool = True, audio: bool = False) -> LocalFlvSubscription:
        if not video and not audio:
            raise ValueError("A local FLV subscriber must select at least one track")
        tag_type = None if video and audio else (_FLV_VIDEO if video else _FLV_AUDIO)
        subscription = LocalFlvSubscription(self, tag_type)
        if self._stopped or self.avc_incompatible:
            subscription.close(source_ended=True)
            return subscription
        self._local_subscribers.add(subscription)
        self._bootstrap_local(subscription)
        self.start()
        return subscription

    def _bootstrap_local(self, subscription: LocalFlvSubscription) -> None:
        tag_type = subscription.tag_type
        if tag_type is None:
            if self._avc_sequence is None or not self._gop:
                return
            if self._use_audio and self._aac_sequence is None:
                return
            ts_ms = self._gop[0][0]
            chunks = [
                _local_header(None),
                build_flv_tag(_FLV_VIDEO, self._avc_sequence, ts_ms, extended=False),
            ]
            if self._use_audio and self._aac_sequence is not None:
                chunks.append(build_flv_tag(_FLV_AUDIO, self._aac_sequence, ts_ms, extended=False))
            chunks.extend(
                wire[:-_EXTENDED_TRAILER.size] for _, wire in self._gop
                if wire[0] in (_FLV_VIDEO, _FLV_AUDIO)
            )
            subscription.camera_clock = self._camera_clock
            subscription.initialized = True
            subscription.push(b"".join(chunks))
            return
        if tag_type == _FLV_VIDEO and self._avc_sequence is not None and self._gop:
            sequence = build_flv_tag(tag_type, self._avc_sequence, self._gop[0][0], extended=False)
            tags = [wire[:-_EXTENDED_TRAILER.size] for _, wire in self._gop if wire[0] == tag_type]
        elif tag_type == _FLV_AUDIO and self._use_audio and self._aac_sequence is not None:
            sequence = build_flv_tag(tag_type, self._aac_sequence, 0, extended=False)
            tags = []
        else:
            return
        subscription.camera_clock = self._camera_clock
        subscription.initialized = True
        subscription.push(b"".join([_local_header(tag_type), sequence, *tags]))

    def _publish_local(self, tag_type: int, standard_wire: bytes) -> None:
        for subscription in tuple(self._local_subscribers):
            if subscription.tag_type is not None and subscription.tag_type != tag_type:
                continue
            if subscription.initialized:
                subscription.push(standard_wire)
            else:
                # The updated GOP or AAC configuration already includes this tag.
                self._bootstrap_local(subscription)

    def _reset_local_media(self) -> None:
        for subscription in tuple(self._local_subscribers):
            subscription.close(source_ended=True)
        self._avc_sequence = self._aac_sequence = None
        self._keyframe = None
        self._keyframe_at = 0.0
        self._gop = []
        self._media_changed.set()

    async def snapshot_keyframe_flv(
        self, timeout: float = 2.0, *, max_age: float = 10.0,
    ) -> bytes | None:
        """Return a fresh IDR and AVC configuration as a video-only FLV."""
        self._snapshot_waiters += 1
        try:
            if not self._stopped:
                self.start()
            async with asyncio.timeout(timeout):
                while not self._stopped and not self.avc_incompatible:
                    if (
                        self._keyframe is not None
                        and self._avc_sequence is not None
                        and time.monotonic() - self._keyframe_at <= max_age
                    ):
                        ts_ms, wire = self._keyframe
                        return (
                            _local_header(_FLV_VIDEO)
                            + build_flv_tag(_FLV_VIDEO, self._avc_sequence, ts_ms, extended=False)
                            + wire[:-_EXTENDED_TRAILER.size]
                        )
                    self._media_changed.clear()
                    await self._media_changed.wait()
        except TimeoutError:
            pass
        finally:
            self._snapshot_waiters -= 1
        return None

    def channel_status(self) -> dict[str, dict[str, object]]:
        return {
            ch: {
                "streamName": sink.stream_name,
                "connected": bool(
                    sink.initialized and sink.writer is not None and not sink.writer.is_closing()
                ),
                "bytesSent": sink.bytes_sent,
            }
            for ch, sink in self._sinks.items()
        }

    def set_channel(self, channel: str, destination: str, stream_name: str) -> bool:
        """Add or update a Protect ingest channel sink without disturbing other channels."""
        existing = self._sinks.get(channel)
        if (
            existing is not None
            and not existing.closed
            and existing.destination == destination
            and existing.stream_name == stream_name
        ):
            return False
        if existing is not None:
            self._teardown_sink_nowait(existing)
        sink = _FlvChannelSink(
            channel=channel,
            destination=destination,
            stream_name=stream_name,
        )
        self._sinks[channel] = sink
        self._refresh_primary_attrs()
        if not self._stopped and self._task is not None and not self._task.done():
            self._maybe_start_sink_connect(sink)
        return True

    def remove_channel(self, channel: str) -> bool:
        """Stop and remove a single channel sink; other active channels keep streaming."""
        sink = self._sinks.pop(channel, None)
        if sink is None:
            return False
        self._teardown_sink_nowait(sink)
        self._refresh_primary_attrs()
        if not self._sinks:
            self.running = False
            self.bytes_sent = 0
        return True

    def _teardown_sink_nowait(self, sink: _FlvChannelSink) -> None:
        sink.closed = True
        if sink.connect_task is not None and not sink.connect_task.done():
            sink.connect_task.cancel()
        sink.connect_task = None
        writer = sink.writer
        sink.writer = None
        sink.reader = None
        sink.initialized = False
        sink.stalled_since_mono = 0.0
        if writer is not None and not writer.is_closing():
            with contextlib.suppress(Exception):
                writer.close()

    def _drop_sink_connection(
        self, sink: _FlvChannelSink, *, reason: str, delay: float | None = None
    ) -> None:
        writer = sink.writer
        sink.writer = None
        sink.reader = None
        sink.initialized = False
        sink.stalled_since_mono = 0.0
        if writer is not None and not writer.is_closing():
            with contextlib.suppress(Exception):
                writer.close()
        wait = sink.backoff if delay is None else delay
        sink.next_connect_mono = time.monotonic() + wait
        sink.backoff = min(15.0, max(0.5, sink.backoff * 2))
        self.last_error = redact_credentials(reason)
        LOG.warning(
            "FLV sink %s[%s] (%s) disconnected (%s); retrying in %.1fs",
            self.device_id,
            sink.channel,
            sink.stream_name,
            self.last_error,
            wait,
        )

    def _maybe_start_sink_connect(self, sink: _FlvChannelSink) -> None:
        if sink.closed or self._stopped:
            return
        if sink.writer is not None:
            return
        if sink.connect_task is not None and not sink.connect_task.done():
            return
        if time.monotonic() < sink.next_connect_mono:
            return
        sink.connect_task = asyncio.create_task(
            self._connect_sink(sink),
            name=f"keystone-flv-sink-{self.device_id}-{sink.channel}",
        )

    async def _connect_sink(self, sink: _FlvChannelSink) -> None:
        writer: asyncio.StreamWriter | None = None
        try:
            host, port, encrypted = parse_flv_destination(sink.destination)
            ssl_ctx = self.client_ssl_context if encrypted else None
            if encrypted and (ssl_ctx is None or not self.expected_fingerprint):
                raise ssl.SSLError(
                    "Encrypted FLV relay requires client_ssl_context and expected_fingerprint"
                )
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port, ssl=ssl_ctx),
                timeout=10.0,
            )
            if encrypted:
                ssl_obj = writer.get_extra_info("ssl_object")
                der = ssl_obj.getpeercert(binary_form=True) if ssl_obj is not None else None
                if not der:
                    raise ssl.SSLError("Encrypted FLV peer presented no TLS certificate")
                actual = cert_fingerprint_sha256(der)
                assert self.expected_fingerprint is not None
                if not hmac.compare_digest(actual, self.expected_fingerprint):
                    raise ssl.SSLError(
                        f"Encrypted FLV peer certificate pin mismatch: expected "
                        f"{self.expected_fingerprint[:16]}..., got {actual[:16]}..."
                    )
            if sink.closed or self._stopped or self._sinks.get(sink.channel) is not sink:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
                return
            sink.reader = reader
            sink.writer = writer
            sink.initialized = False
            sink.backoff = 1.0
            sink.stalled_since_mono = 0.0
        except asyncio.CancelledError:
            if writer is not None and not writer.is_closing():
                writer.close()
            raise
        except Exception as exc:
            if writer is not None and not writer.is_closing():
                writer.close()
            if not sink.closed and not self._stopped and self._sinks.get(sink.channel) is sink:
                self._drop_sink_connection(sink, reason=f"{type(exc).__name__}: {exc}")
        finally:
            if sink.connect_task is asyncio.current_task():
                sink.connect_task = None

    async def _reset_all_sinks(self) -> None:
        """Close all sink sockets cleanly (called before restarting ffmpeg with fresh timestamps)."""
        for sink in list(self._sinks.values()):
            if sink.connect_task is not None and not sink.connect_task.done():
                sink.connect_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sink.connect_task
            sink.connect_task = None
            writer = sink.writer
            sink.writer = None
            sink.reader = None
            sink.initialized = False
            sink.next_connect_mono = 0.0
            sink.backoff = 1.0
            sink.stalled_since_mono = 0.0
            if writer is not None:
                if not writer.is_closing():
                    writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

    def current_clocks(self) -> tuple[int, int]:
        """Return synchronized (wall_ms, stream_ms) for EventSmartDetect payloads."""
        now_wall = int(time.time() * 1000) + self._clock_offset_ms()
        if self.last_wall_clock_ms > 0:
            delta = max(0, now_wall - self.last_wall_clock_ms)
            return now_wall, self.last_stream_clock_ms + delta
        return now_wall, self.last_stream_clock_ms

    def start(self) -> None:
        if self._stopping or self.avc_incompatible or (self._task is not None and not self._task.done()):
            return
        self._stopped = False
        self._stream_established = False
        self._last_stderr = ""
        self._consecutive_failures = 0
        self._use_audio = self.include_audio
        self._audio_header_failures = 0
        self._next_audio_retry_mono = 0.0
        self._task = asyncio.create_task(self._run_loop(), name=f"keystone-flv-{self.device_id}")

    async def stop(self) -> None:
        self._stopped = True
        self._stopping = True
        try:
            self._reset_local_media()
            for sink in list(self._sinks.values()):
                self._teardown_sink_nowait(sink)
            task = self._task
            if task is not None:
                task.cancel()
            proc = self._proc
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                if self._task is task:
                    self._task = None
            await terminate_process(proc)
            self._proc = None
            await self._reset_all_sinks()
            self.running = False
        finally:
            self._stopping = False

    async def _run_loop(self) -> None:
        backoff = 1.0
        just_fell_back_to_video = False
        last_warn_mono = 0.0
        last_warn_key = ""
        while not self._stopped:
            if not self._sinks and not self.has_local_consumers:
                self.running = False
                await asyncio.sleep(0.2)
                continue
            if (
                self.include_audio
                and not self._use_audio
                and not just_fell_back_to_video
                and time.monotonic() >= self._next_audio_retry_mono
            ):
                self._use_audio = True
                LOG.info(
                    "FLV relay retrying audio on reconnect for %s (%s)",
                    self.device_id,
                    self.stream_name or ",".join(self._sinks),
                )
            just_fell_back_to_video = False
            self._stream_established = False
            self._last_stderr = ""
            self._clock_startup_failed = False
            delay = 1.0
            try:
                await self._stream_once()
                backoff = 1.0
                self._consecutive_failures = 0
                last_warn_key = ""
            except asyncio.CancelledError:
                raise
            except _ClockProbeStartupError:
                delay = 0.0  # Reconnect without the probe during its cooldown.
            except _TranscodeSwitch:
                delay = 0.0
            except _AudioHeaderError as exc:
                if self._stopped:
                    break
                self._use_audio = False
                just_fell_back_to_video = True
                self._audio_header_failures += 1
                retry_wait = min(
                    self.audio_retry_max_cooldown,
                    self.audio_retry_cooldown * (2 ** min(self._audio_header_failures - 1, 4)),
                )
                self._next_audio_retry_mono = time.monotonic() + retry_wait
                self.last_error = (
                    f"{exc}. Using video-only and retrying audio on reconnect after {retry_wait:.0f}s"
                )
                LOG.info(
                    "FLV relay for %s (%s). %s",
                    self.device_id,
                    self.stream_name or ",".join(self._sinks),
                    self.last_error,
                )
                delay = 0.5
                backoff = 1.0
            except Exception as exc:
                if self._stopped:
                    break
                if self._stream_established:
                    # Streaming succeeded before this drop; start reconnect backoff fresh.
                    backoff = 1.0
                    self._consecutive_failures = 0
                    last_warn_key = ""
                delay = backoff
                backoff = min(15.0, backoff * 2)
                detail = f"{type(exc).__name__}: {exc}"
                if self._last_stderr:
                    detail = f"{detail} (ffmpeg: {self._last_stderr})"
                self.last_error = redact_stream_urls(detail, stream_url=self.rtsp_url)
                if self.transcoding and not self._transcode_verified:
                    # The VA-API encode has never worked here; give up as for a plain H.265
                    # rejection so analysis falls back to direct RTSP.
                    self.avc_incompatible = True
                    self.last_error = (
                        "Re-encoding the camera stream to H.264 with VA-API failed, and AI Port "
                        "live view and recording require H.264 (AVC). Set the camera's main stream "
                        f"encoding to H.264 ({self.last_error})"
                    )
                if self.avc_incompatible:
                    LOG.warning("FLV relay for %s unavailable (%s)", self.device_id, self.last_error)
                    break
                self._consecutive_failures += 1
                error_key = _HEX_ADDR_RE.sub("0x", self.last_error)
                now_mono = time.monotonic()
                should_warn = (
                    self._consecutive_failures == 1
                    or error_key != last_warn_key
                    or (now_mono - last_warn_mono) >= _OUTAGE_WARN_INTERVAL_SECONDS
                )
                if should_warn:
                    suffix = (
                        f" ({self._consecutive_failures} consecutive failures)"
                        if self._consecutive_failures > 1
                        else ""
                    )
                    LOG.warning(
                        "FLV relay for %s (%s) interrupted (%s)%s; retrying in %.0fs",
                        self.device_id,
                        self.stream_name or ",".join(self._sinks),
                        self.last_error,
                        suffix,
                        delay,
                    )
                    last_warn_mono = now_mono
                    last_warn_key = error_key
                else:
                    LOG.debug(
                        "FLV relay for %s (%s) still interrupted (%s; attempt %d); retrying in %.0fs",
                        self.device_id,
                        self.stream_name or ",".join(self._sinks),
                        self.last_error,
                        self._consecutive_failures,
                        delay,
                    )
            finally:
                self.running = False
                self._reset_local_media()
                if not self._stopped:
                    self.restarts += 1
            if not self._stopped:
                await asyncio.sleep(delay)

    def _write_to_sink(self, sink: _FlvChannelSink, data: bytes) -> bool:
        writer = sink.writer
        if writer is None or sink.closed:
            return False
        if writer.is_closing() or (sink.reader is not None and sink.reader.at_eof()):
            self._drop_sink_connection(sink, reason="FLV ingest socket closed by Protect", delay=0.5)
            return False
        transport = writer.transport
        if transport is None:
            self._drop_sink_connection(sink, reason="FLV ingest socket closed by Protect", delay=0.5)
            return False
        if transport.get_write_buffer_size() > MAX_SINK_WRITE_BUFFER:
            self._drop_sink_connection(sink, reason="FLV ingest socket stalled (write buffer full)")
            return False
        try:
            writer.write(data)
            sink.bytes_sent += len(data)
            self.bytes_sent += len(data)
            buffered = transport.get_write_buffer_size()
            if buffered > MAX_SINK_WRITE_BUFFER:
                self._drop_sink_connection(sink, reason="FLV ingest socket stalled (write buffer full)")
                return False
            if buffered >= 65536:
                now = time.monotonic()
                if sink.stalled_since_mono == 0.0:
                    sink.stalled_since_mono = now
                elif now - sink.stalled_since_mono >= 2.0:
                    self._drop_sink_connection(sink, reason="FLV ingest socket stalled (write buffer full)")
                    return False
            else:
                sink.stalled_since_mono = 0.0
            return True
        except Exception as exc:
            self._drop_sink_connection(sink, reason=f"{type(exc).__name__}: {exc}")
            return False

    def _bootstrap_sink(
        self,
        sink: _FlvChannelSink,
        *,
        ext_head: bytes,
        cached_metadata: bytes | None,
        cached_avc_seq: bytes,
        cached_aac_seq: bytes | None,
        gop_tags: list[tuple[int, bytes]],
        ts_ms: int,
        now_mono: float,
    ) -> bool:
        bootstrap_ts = gop_tags[0][0] if gop_tags else ts_ms
        wall_ms = int(time.time() * 1000) + self._clock_offset_ms()
        bootstrap_wall_ms = max(0, wall_ms - max(0, ts_ms - bootstrap_ts))

        meta_data = (
            _rewrite_metadata_stream_name(cached_metadata, sink.stream_name)
            if cached_metadata is not None
            else _amf0_string("onMetaData") + encode_amf0_object({"streamName": sink.stream_name})
        )
        chunks = [
            ext_head,
            build_flv_tag(_FLV_SCRIPT, meta_data, bootstrap_ts),
            build_flv_tag(_FLV_VIDEO, cached_avc_seq, bootstrap_ts),
        ]
        if cached_aac_seq is not None:
            chunks.append(build_flv_tag(_FLV_AUDIO, cached_aac_seq, bootstrap_ts))
        chunks.append(build_clock_sync_tag(bootstrap_ts, bootstrap_wall_ms))
        for _tag_ts, tag_wire in gop_tags:
            chunks.append(tag_wire)

        if not self._write_to_sink(sink, b"".join(chunks)):
            return False
        sink.initialized = True
        sink.last_sync_mono = now_mono
        sink.backoff = 1.0
        host, port, encrypted = parse_flv_destination(sink.destination)
        LOG.info(
            "FLV relay active for %s [%s] -> %s:%d (streamName=%s, encrypted=%s)",
            self.device_id,
            sink.channel,
            host,
            port,
            sink.stream_name,
            encrypted,
        )
        return True

    async def _stream_once(self) -> None:
        args = [
            self.ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "+genpts+nobuffer",
            "-rtsp_transport",
            "tcp",
            "-probesize",
            "1000000",
            "-analyzeduration",
            "2000000",
        ]
        if self.transcoding:
            args.extend([
                "-hwaccel", "vaapi", "-hwaccel_device", self.transcode_vaapi_device,
                "-hwaccel_output_format", "vaapi",
            ])
        args.extend(["-i", self.rtsp_url, "-map", "0:v:0"])
        if self.transcoding:
            # Keep the camera's keyframes so GOPs line up; no B-frames for Protect's FLV ingest.
            args.extend([
                "-c:v", "h264_vaapi", "-profile:v", "high", "-bf", "0",
                "-b:v", "8M", "-maxrate", "12M", "-force_key_frames", "source",
            ])
        else:
            args.extend(["-c:v", "copy"])
        args.extend([
            # Protect's relay needs legacy AVC tags even when FFmpeg can mux other codecs.
            "-tag:v",
            str(_FLV_AVC_CODEC_TAG),
        ])
        if self._use_audio:
            args.extend(["-map", "0:a:0?", "-c:a", "aac", "-ar", "48000", "-ac", "1", "-b:a", "64k"])
        else:
            args.append("-an")
        args.extend(
            [
                "-f",
                "flv",
                "-flvflags",
                "no_duration_filesize",
                "-metadata",
                f"streamName={_STREAM_NAME_PLACEHOLDER}",
                "pipe:1",
            ]
        )

        if not self._camera_clock_enabled or time.monotonic() < self._clock_retry_at:
            await self._stream_flv(args)
            return

        camera_clock = CameraClock()
        read_fd, write_fd = os.pipe()
        probe_read = os.fdopen(read_fd, "rb", buffering=0)
        probe_write = os.fdopen(write_fd, "wb", buffering=0)
        transport: asyncio.ReadTransport | None = None
        probe_task: asyncio.Task[None] | None = None
        try:
            stream = asyncio.StreamReader()
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(stream), probe_read,
            )
            probe_task = asyncio.create_task(camera_clock.read_probe(stream, self.device_id))
            self._camera_clock = camera_clock
            # Both muxers use the same FFmpeg input origin without -copyts.
            await self._stream_flv(
                [*args, *CameraClock.probe_output_args(write_fd)], probe_write=probe_write,
            )
        except Exception as exc:
            if not self._stream_established and not self.avc_incompatible and self._clock_startup_failed:
                self._clock_retry_at = time.monotonic() + self._clock_backoff
                self._clock_backoff = min(15.0, self._clock_backoff * 2)
                LOG.warning("AI Port camera clock probe startup failed for %s", self.device_id)
                raise _ClockProbeStartupError from exc
            raise
        finally:
            probe_write.close()
            if probe_task is not None:
                probe_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await probe_task
            if transport is not None:
                transport.close()
            else:
                probe_read.close()
            self._camera_clock = None
            if camera_clock.calibrated:
                self._clock_backoff = 1.0
                self._clock_retry_at = 0.0

    async def _stream_flv(
        self, args: list[str], *, probe_write: BinaryIO | None = None,
        local_subscription: LocalFlvSubscription | None = None,
    ) -> None:
        # Dial all registered sinks concurrently while ffmpeg starts pulling RTSP
        for sink in list(self._sinks.values()):
            self._maybe_start_sink_connect(sink)

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE if local_subscription is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **({"pass_fds": (probe_write.fileno(),)} if probe_write is not None else {}),
        )
        self._proc = proc
        if probe_write is not None:
            probe_write.close()
        assert proc.stdout is not None
        stderr_task = asyncio.create_task(self._drain_stderr(proc))
        feed_task = None
        if local_subscription is not None:
            assert proc.stdin is not None
            feed_task = asyncio.create_task(local_subscription.feed(proc.stdin))
        try:
            # Read 9-byte FLV header + 4-byte PreviousTagSize0; set Protect extendedFormat bit (0x02)
            header_timeout = (
                self.audio_header_timeout if self._use_audio else self.video_header_timeout
            )
            try:
                flv_head = await asyncio.wait_for(
                    proc.stdout.readexactly(13),
                    timeout=header_timeout,
                )
            except TimeoutError as exc:
                if self._use_audio:
                    raise _AudioHeaderError(
                        f"FLV header timed out after {header_timeout:.1f}s with audio enabled"
                    ) from exc
                raise
            except asyncio.IncompleteReadError as exc:
                # FFmpeg can close stdout before its startup error arrives on stderr.
                await asyncio.wait({stderr_task}, timeout=_STDERR_DRAIN_TIMEOUT)
                if _FLV_AVC_TAG_REJECTION in self._last_stderr:
                    if self.transcode_vaapi_device and not self.transcoding:
                        self.transcoding = True
                        LOG.info(
                            "FLV relay for %s: source is not H.264, re-encoding with VA-API (%s)",
                            self.device_id, self.transcode_vaapi_device,
                        )
                        raise _TranscodeSwitch from exc
                    self.avc_incompatible = True
                    raise RuntimeError(
                        "AI Port live view and recording require H.264 (AVC). "
                        "Set the camera's main stream encoding to H.264"
                    ) from exc
                if self._use_audio and _AUDIO_OUTPUT_INIT_ERROR_RE.match(self._last_stderr):
                    raise _AudioHeaderError(
                        "FFmpeg could not initialize audio before writing the FLV header"
                    ) from exc
                raise
            if not flv_head.startswith(b"FLV"):
                raise RuntimeError(f"FFmpeg did not emit FLV header: {flv_head[:4]!r}")
            if self._use_audio:
                self._audio_header_failures = 0
                self._next_audio_retry_mono = 0.0
            ext_head = bytes([*flv_head[:4], (flv_head[4] & 0x05) | 0x02, *flv_head[5:]])
            self.last_error = None

            cached_metadata: bytes | None = None
            cached_avc_seq: bytes | None = None
            cached_aac_seq: bytes | None = None
            avc_nal_length_size = 4
            logged_nal_strip = False
            gop_tags: list[tuple[int, bytes]] = []
            gop_bytes = 0
            local_gop_tags: list[tuple[int, bytes]] = []
            local_gop_bytes = 0

            while not self._stopped and (self._sinks or self.has_local_consumers):
                tag_hdr = await asyncio.wait_for(proc.stdout.readexactly(11), timeout=20.0)
                tag_type = tag_hdr[0]
                data_size = (tag_hdr[1] << 16) | (tag_hdr[2] << 8) | tag_hdr[3]
                ts_ms = (
                    (tag_hdr[7] << 24)
                    | (tag_hdr[4] << 16)
                    | (tag_hdr[5] << 8)
                    | tag_hdr[6]
                )
                body_and_prev = await asyncio.wait_for(
                    proc.stdout.readexactly(data_size + 4), timeout=20.0
                )
                data = body_and_prev[:-4]

                if tag_type == _FLV_SCRIPT:
                    cached_metadata = data
                    for sink in list(self._sinks.values()):
                        if sink.initialized:
                            fixed = _rewrite_metadata_stream_name(data, sink.stream_name)
                            self._write_to_sink(
                                sink, build_flv_tag(_FLV_SCRIPT, fixed, ts_ms)
                            )
                    continue

                if tag_type == _FLV_VIDEO and data_size >= 2 and data[0] == 0x17 and data[1] == 0x00:
                    if data_size >= 10 and data[5] == 0x01:
                        avc_nal_length_size = (data[9] & 0x03) + 1
                    cached_avc_seq = normalize_avc_sequence_header(data)
                    if data != self._avc_sequence:
                        self._keyframe = None
                        self._keyframe_at = 0.0
                        gop_tags = []
                        gop_bytes = 0
                        local_gop_tags = []
                        local_gop_bytes = 0
                        self._gop = []
                    self._avc_sequence = data
                    self._publish_local(tag_type, build_flv_tag(_FLV_VIDEO, data, ts_ms, extended=False))
                    seq_wire = build_flv_tag(_FLV_VIDEO, cached_avc_seq, ts_ms)
                    for sink in list(self._sinks.values()):
                        if sink.initialized:
                            self._write_to_sink(sink, seq_wire)
                    continue

                if (
                    tag_type == _FLV_AUDIO
                    and data_size >= 2
                    and (data[0] >> 4) == 10
                    and data[1] == 0x00
                ):
                    cached_aac_seq = data
                    self._aac_sequence = data
                    std_seq = build_flv_tag(_FLV_AUDIO, cached_aac_seq, ts_ms, extended=False)
                    seq_wire = std_seq + build_extended_trailer(ts_ms)
                    self._publish_local(tag_type, std_seq)
                    for sink in list(self._sinks.values()):
                        if sink.initialized:
                            self._write_to_sink(sink, seq_wire)
                    continue

                protect_data: bytes | None = data
                if tag_type == _FLV_VIDEO:
                    protect_data = strip_avc_aux_nalus(data, nal_length_size=avc_nal_length_size)
                    if protect_data is not data and not logged_nal_strip:
                        LOG.debug("Stripped H.264 AUD/SEI for %s", self.device_id)
                        logged_nal_strip = True

                now_mono = time.monotonic()
                is_keyframe = (
                    tag_type == _FLV_VIDEO
                    and data_size >= 2
                    and data[0] == 0x17
                    and data[1] == 0x01
                    and protect_data is not None
                )
                std_wire = tag_hdr + body_and_prev
                raw_wire = std_wire + build_extended_trailer(ts_ms)
                wall_ms = int(time.time() * 1000) + self._clock_offset_ms()

                if tag_type in (_FLV_VIDEO, _FLV_AUDIO):
                    if not self._stream_established:
                        self._stream_established = True
                        self._transcode_verified |= self.transcoding
                        if self._consecutive_failures > 0:
                            LOG.info(
                                "FLV relay for %s (%s) recovered after %d failed attempt(s)",
                                self.device_id,
                                self.stream_name or ",".join(self._sinks),
                                self._consecutive_failures,
                            )
                            self._consecutive_failures = 0
                    self.last_stream_clock_ms = ts_ms
                    self.last_wall_clock_ms = wall_ms

                # Keep raw video tags (including recovery-point SEI on open-GOP streams) for local decoders.
                local_gop_tags, local_gop_bytes = _update_gop_cache(
                    local_gop_tags, local_gop_bytes, ts_ms, raw_wire, is_keyframe=is_keyframe
                )
                if is_keyframe:
                    self._keyframe = local_gop_tags[0]
                    self._keyframe_at = now_mono
                    self._media_changed.set()
                self._gop = local_gop_tags
                if tag_type in (_FLV_VIDEO, _FLV_AUDIO):
                    self._publish_local(tag_type, std_wire)

                if protect_data is None:
                    continue

                protect_wire = (
                    raw_wire
                    if protect_data is data
                    else build_flv_tag(_FLV_VIDEO, protect_data, ts_ms)
                )
                gop_tags, gop_bytes = _update_gop_cache(
                    gop_tags, gop_bytes, ts_ms, protect_wire, is_keyframe=is_keyframe
                )

                any_active = False
                for sink in list(self._sinks.values()):
                    if sink.closed:
                        continue
                    if sink.writer is None:
                        self._maybe_start_sink_connect(sink)
                        continue
                    if not sink.initialized:
                        if cached_avc_seq is None or not gop_tags:
                            continue
                        ok = self._bootstrap_sink(
                            sink,
                            ext_head=ext_head,
                            cached_metadata=cached_metadata,
                            cached_avc_seq=cached_avc_seq,
                            cached_aac_seq=cached_aac_seq,
                            gop_tags=gop_tags[:-1],
                            ts_ms=ts_ms,
                            now_mono=now_mono,
                        )
                        if not ok:
                            continue
                    elif is_keyframe and now_mono - sink.last_sync_mono >= 2.0:
                        sync_wire = build_clock_sync_tag(ts_ms, wall_ms)
                        if not self._write_to_sink(sink, sync_wire):
                            continue
                        sink.last_sync_mono = now_mono

                    if self._write_to_sink(sink, protect_wire):
                        any_active = True

                self.running = any_active and bool(self._sinks)
        finally:
            if local_subscription is not None:
                local_subscription.close()
            if feed_task is not None:
                feed_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await feed_task
            await terminate_process(proc)
            self._proc = None
            if self._stopped:
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stderr_task
            else:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stderr_task, timeout=_STDERR_DRAIN_TIMEOUT)
            await self._reset_all_sinks()

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stderr is None:
            return
        while True:
            line = await proc.stderr.readline()
            if not line:
                return
            text = redact_stream_urls(
                line.decode("utf-8", errors="replace").strip(),
                stream_url=self.rtsp_url,
            )
            if text:
                if self._camera_clock is not None and _CLOCK_STARTUP_ERROR.search(text):
                    self._clock_startup_failed = True
                clipped = text[:240]
                if _FLV_AVC_TAG_REJECTION in clipped or not (
                    _FLV_AVC_TAG_REJECTION in self._last_stderr
                    or _AUDIO_OUTPUT_INIT_ERROR_RE.match(self._last_stderr)
                ):
                    self._last_stderr = clipped
                LOG.debug("ffmpeg[%s]: %s", self.device_id, clipped)
