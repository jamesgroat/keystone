"""Bounded profile preparation/fallback against actual generated AVC and FFmpeg."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import re
import shutil
import signal
import struct
import time
from collections import Counter

import pytest
from PIL import Image

from keystone.aiport_flv import FlvStreamRelay, build_flv_tag, terminate_process
from keystone.aiport_profile_relay import ProfileRelay

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(not FFMPEG, reason="requires installed FFmpeg/libx264")


async def _run(*args, data=None, return_stderr=False):
    proc = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.PIPE if data is not None else None,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(data), 10)
        assert proc.returncode == 0, err.decode()
        return err if return_stderr else out
    finally:
        await terminate_process(proc)


def _tags(data):
    assert data[:3] == b"FLV"
    pos = 13
    while pos < len(data):
        size = int.from_bytes(data[pos + 1:pos + 4], "big")
        ts = int.from_bytes(data[pos + 7:pos + 8] + data[pos + 4:pos + 7], "big")
        yield data[pos], ts, data[pos + 11:pos + 11 + size]
        pos += size + 15
    assert pos == len(data)


@pytest.fixture
async def sources(tmp_path, monkeypatch):
    paths = {}
    for name, size, fps in (("paired", "320x192", 15), ("candidate", "160x96", 8)):
        path = tmp_path / f"{name}.flv"
        await _run(
            FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", "3", "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast",
            "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-bf", "0", "-g", str(fps),
            "-c:a", "aac", "-f", "flv", str(path),
        )
        paths[name] = path
    pulls = Counter()
    guards = []

    class GuardAdapter:
        def __init__(self, url):
            assert url == "rtsp://192.0.2.20/profile"
            self.url = "rtsp://127.0.0.1/guarded-candidate"

        async def __aenter__(self):
            guards.append("open")
            return self

        async def __aexit__(self, *_):
            guards.append("close")

    monkeypatch.setattr("keystone.aiport_profile_relay.RtspOriginGuard", GuardAdapter)

    async def file_stream(self):
        # Only the test transport is adapted. Production still goes through the
        # origin guard and the ordinary shared-reader FLV parser/subscriptions.
        if self.rtsp_url == "rtsp://127.0.0.1/guarded-candidate":
            name = "candidate"
        else:
            assert self.rtsp_url == "rtsp://192.0.2.10/paired"
            name = "paired"
        pulls[name] += 1
        args = [
            FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-re",
            "-stream_loop", "-1", "-i", str(paths[name]), "-map", "0:v:0", "-c:v", "copy",
        ]
        args.extend(["-map", "0:a:0", "-c:a", "copy"] if self.include_audio else ["-an"])
        args.extend(["-flush_packets", "1", "-f", "flv", "pipe:1"])
        await self._stream_flv(args)

    monkeypatch.setattr(FlvStreamRelay, "_stream_once", file_stream)
    procs = []
    launch = asyncio.create_subprocess_exec

    async def record_launch(*args, **kwargs):
        proc = await launch(*args, **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_launch)
    return pulls, guards, procs


def _paired(audio=True):
    return FlvStreamRelay(
        ffmpeg_path=FFMPEG, device_id="paired", rtsp_url="rtsp://192.0.2.10/paired",
        include_audio=audio, camera_clock=True,
    )


def _profile(paired, **kwargs):
    return ProfileRelay(
        paired_relay=paired, ffmpeg_path=FFMPEG, device_id="profile",
        rtsp_url="rtsp://192.0.2.20/profile", width=kwargs.pop("width", 160), height=96, fps=8,
        include_audio=paired.include_audio, **kwargs,
    )


@pytest.mark.parametrize("audio,failure", [(True, "exit"), (True, "stall"), (False, "exit")])
async def test_prepared_candidate_failure_preserves_local_fallback_format(sources, audio, failure):
    pulls, guards, procs = sources
    tasks_before = set(asyncio.all_tasks())
    paired = _paired(audio)
    paired.last_stream_clock_ms, paired.last_wall_clock_ms = 123, 456
    profile = _profile(paired, camera_clock=True)
    local = None
    ingests = []
    handlers = set()
    received = asyncio.Event()

    async def ingest(reader, writer):
        task = asyncio.current_task()
        handlers.add(task)
        data = bytearray()
        ingests.append(data)
        try:
            while chunk := await reader.read(65536):
                data.extend(chunk)
                received.set()
        finally:
            writer.close()
            await writer.wait_closed()
            handlers.discard(task)

    server = await asyncio.start_server(ingest, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        with pytest.raises(RuntimeError, match="prepared"):
            profile.set_channel("video3", "tcp://127.0.0.1:9", "low")
        assert await profile.prepare(timeout=6)
        assert profile.active_channels == [] and paired._task is None
        assert profile._camera_clock is None and not profile._camera_clock_enabled
        assert (paired.last_stream_clock_ms, paired.last_wall_clock_ms) == (123, 456)
        assert profile.current_clocks() == paired.current_clocks()
        # Candidate remains alive without a committed sink; no speculative retries.
        await asyncio.sleep(0.2)
        assert pulls == {"candidate": 1}
        assert profile.source_kind == "profile"
        profile.set_channel("video3", f"tcp://127.0.0.1:{port}", "low")
        await asyncio.wait_for(received.wait(), 2)
        assert profile._sinks["video3"].initialized
        assert profile._proc is not None
        failed_at = time.monotonic()
        if failure == "stall":
            os.kill(profile._proc.pid, signal.SIGSTOP)
        else:
            profile._proc.terminate()
        async with asyncio.timeout(8):
            while not profile.fallback_active:
                await asyncio.sleep(0.02)
            local = profile.subscribe_local(video=True, audio=audio)
            bootstrap = await local.read()
            assert bootstrap is not None
        latency = time.monotonic() - failed_at
        assert latency < 8
        print(f"fallback {audio=} {failure=}: {latency:.3f}s")
        chunks = [bootstrap]
        until = time.monotonic() + 1.3
        while time.monotonic() < until:
            chunk = await asyncio.wait_for(local.read(), 2)
            assert chunk is not None
            chunks.append(chunk)
        local.close()
        local = None
        wire = b"".join(chunks)
        assert wire[4] == (5 if audio else 1)
        tags = list(_tags(wire))
        video_ts = [ts for kind, ts, data in tags if kind == 9 and data[1] == 1]
        assert len(video_ts) >= 8
        assert all(b - a == 125 for a, b in zip(video_ts, video_ts[1:], strict=False))
        assert any(kind == 8 and data[1] == 1 for kind, _, data in tags) == audio
        png = await _run(
            FFMPEG, "-v", "error", "-f", "flv", "-i", "pipe:0", "-frames:v", "1",
            "-threads", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1", data=wire,
        )
        with Image.open(io.BytesIO(png)) as image:
            image.load()
            assert image.size == (160, 96)
        # Inspect the actual decoded stream, not the requested filter arguments.
        # CI's imageio-ffmpeg supplies FFmpeg but no separate ffprobe executable.
        decoded = (await _run(
            FFMPEG, "-hide_banner", "-v", "info", "-xerror", "-f", "flv", "-i", "pipe:0",
            "-map", "0", "-vf", "showinfo", "-f", "null", "-",
            data=wire, return_stderr=True,
        )).decode()
        assert re.search(r"Stream #0:\d+.*: Video: h264\b", decoded)
        frames = re.findall(r"\[Parsed_showinfo_.*\bn:\s*\d+.*", decoded)
        assert len(frames) == len(video_ts)
        assert all("fmt:yuv420p " in frame for frame in frames)
        assert all(re.search(r"\btype:[IP]\b", frame) for frame in frames)
        assert bool(re.search(r"Stream #0:\d+.*: Audio: aac\b", decoded)) == audio
        assert pulls == {"candidate": 1, "paired": 1}
        assert guards == ["open", "close"]
        assert profile.paired_relay is paired and profile.fallback_active
        assert profile.source_kind == "fallback"
        assert len(ingests) == 2 and all(data[:3] == b"FLV" for data in ingests)
        assert profile._sinks["video3"].initialized
        # The Protect ingest needs full FLV metadata, not just a rewritten streamName.
        ingest = ingests[-1]
        assert ingest[13] == 18
        metadata_size = int.from_bytes(ingest[14:17], "big")
        metadata = ingest[24:24 + metadata_size]
        assert b"onMetaData" in metadata
        for name, value in (("width", 160), ("height", 96), ("framerate", 8), ("videocodecid", 7)):
            key = name.encode()
            assert struct.pack(">H", len(key)) + key + b"\0" + struct.pack(">d", value) in metadata
        assert b"\x00\x0astreamName\x02\x00\x03low" in metadata
    finally:
        if local is not None:
            local.close()
        await profile.stop()
        await paired.stop()
        server.close()
        await server.wait_closed()
        await asyncio.gather(*handlers)
    assert not paired._local_subscribers and not profile._local_subscribers
    assert all(p.returncode is not None for p in procs)
    await asyncio.sleep(0)
    assert not (set(asyncio.all_tasks()) - tasks_before)


@pytest.mark.parametrize("mode", ["unavailable", "wrong_dimensions", "invalid_avc"])
async def test_prepare_failure_has_no_sink_or_event_clock_side_effects(sources, monkeypatch, mode):
    paired = _paired()
    paired.set_channel("video3", "tcp://127.0.0.1:9", "old")
    old_sink = paired._sinks["video3"]
    paired.last_stream_clock_ms, paired.last_wall_clock_ms = 123, 456
    profile = _profile(paired, width=320 if mode == "wrong_dimensions" else 160)
    if mode == "unavailable":
        async def unavailable():
            raise OSError("candidate unavailable")
        monkeypatch.setattr(profile, "_guarded_candidate", unavailable)
    elif mode == "invalid_avc":
        async def invalid(*_, **__):
            return (
                b"FLV\x01\x01\0\0\0\x09\0\0\0\0"
                + build_flv_tag(9, b"\x17\0\0\0\0bad avc", 0, extended=False)
                + build_flv_tag(9, b"\x17\x01\0\0\0bad IDR", 0, extended=False)
            )
        monkeypatch.setattr(profile, "snapshot_keyframe_flv", invalid)
    try:
        assert not await profile.prepare(timeout=1.5)
        assert paired._sinks == {"video3": old_sink} and not old_sink.closed
        assert (paired.last_stream_clock_ms, paired.last_wall_clock_ms) == (123, 456)
        assert paired._task is None and paired._proc is None
        assert profile.active_channels == [] and not profile.fallback_active
        assert profile._task is None and profile._proc is None
        assert all(p.returncode is not None for p in sources[2])
    finally:
        await profile.stop()
        await paired.stop()


async def test_mux_bootstrap_backpressure_and_feed_cleanup(monkeypatch):
    relay = _paired()
    monkeypatch.setattr(relay, "start", lambda: None)
    relay._avc_sequence = b"\x17\0avc"
    relay._aac_sequence = b"\xaf\0aac"
    relay._gop = [
        (100, build_flv_tag(9, b"\x17\x01IDR", 100)),
        (110, build_flv_tag(8, b"\xaf\x01audio", 110)),
    ]
    mux = relay.subscribe_local(video=True, audio=True)
    stalled = relay.subscribe_local(video=True, audio=True)
    bootstrap = await mux.read()
    assert bootstrap is not None and bootstrap[4] == 5
    assert [kind for kind, _, _ in _tags(bootstrap)] == [9, 8, 9, 8]
    draining = asyncio.Event()
    aborted = asyncio.Event()

    class BlockedInput:
        def __init__(self):
            self.transport = self

        def write(self, _):
            pass

        async def drain(self):
            draining.set()
            await aborted.wait()
            raise ConnectionResetError

        def is_closing(self):
            return False

        def abort(self):
            aborted.set()

        def close(self):
            aborted.set()

    feed = asyncio.create_task(stalled.feed(BlockedInput()))
    try:
        await asyncio.wait_for(draining.wait(), 1)
        for _ in range(257):
            relay._publish_local(8, b"audio")
            assert (await mux.read()) == b"audio"
        assert stalled.closed and stalled.source_ended
        await asyncio.wait_for(feed, 1)
        assert stalled._queued_bytes == 0
        assert mux in relay._local_subscribers and stalled not in relay._local_subscribers
        relay._reset_local_media()
        assert mux.closed and mux.source_ended and await mux.read() is None
    finally:
        stalled.close()
        mux.close()
        feed.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await feed
        await relay.stop()


async def test_mux_waits_for_both_configurations_and_gop(monkeypatch):
    relay = _paired()
    monkeypatch.setattr(relay, "start", lambda: None)
    mux = relay.subscribe_local(video=True, audio=True)
    relay._avc_sequence = b"\x17\0avc"
    relay._publish_local(9, b"not yet")
    assert not mux.initialized
    relay._gop = [(100, build_flv_tag(9, b"\x17\x01IDR", 100))]
    relay._publish_local(9, b"not yet")
    assert not mux.initialized
    relay._aac_sequence = b"\xaf\0aac"
    relay._publish_local(8, b"config")
    assert mux.initialized
    mux.close()
    await relay.stop()


@pytest.mark.parametrize("audio", [True, False])
async def test_paired_only_prepare_proves_format_audio_without_guard_or_alternate_pull(sources, audio):
    pulls, guards, procs = sources
    tasks_before = set(asyncio.all_tasks())
    paired = _paired(audio)
    profile = _profile(paired, fallback_only=True)
    local = None
    try:
        assert await profile.prepare(timeout=6)
        assert profile.source_kind == "fallback" and profile.fallback_active
        assert profile.active_channels == []
        assert paired._task is not None  # existing shared reader, never a second RTSP pull
        assert paired._camera_clock_enabled and profile.paired_relay is paired
        assert profile._camera_clock is None and not profile._camera_clock_enabled
        local = profile.subscribe_local(video=True, audio=audio)
        chunks = [await asyncio.wait_for(local.read(), 2)]
        until = time.monotonic() + 1.3
        while time.monotonic() < until:
            chunk = await asyncio.wait_for(local.read(), 2)
            assert chunk is not None
            chunks.append(chunk)
        wire = b"".join(chunks)
        assert wire[4] == (5 if audio else 1)
        tags = list(_tags(wire))
        timestamps = [ts for kind, ts, data in tags if kind == 9 and data[1] == 1]
        assert len(timestamps) >= 8
        assert all(b - a == 125 for a, b in zip(timestamps, timestamps[1:], strict=False))
        assert any(kind == 8 and data[1] == 1 for kind, _, data in tags) == audio
        png = await _run(
            FFMPEG, "-v", "error", "-f", "flv", "-i", "pipe:0", "-frames:v", "1",
            "-threads", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1", data=wire,
        )
        with Image.open(io.BytesIO(png)) as image:
            image.load()
            assert image.size == (160, 96)
        assert pulls == {"paired": 1} and guards == []
    finally:
        if local is not None:
            local.close()
        await profile.stop()
        assert not paired._local_subscribers
        await paired.stop()
    assert all(proc.returncode is not None for proc in procs)
    await asyncio.sleep(0)
    assert not (set(asyncio.all_tasks()) - tasks_before)
