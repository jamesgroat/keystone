"""Optional, prepare-gated profile relay; never an event-clock or camera owner.

A guarded alternative is copied only after a real AVC IDR decodes at the requested
size. Later failure latches a local subscription to the *existing* paired relay.
Fallback intentionally pays a software encode cost to preserve WxH/fps/audio:
libx264 ultrafast/zerolatency, one thread/slice, yuv420p, no B frames, AAC audio.
There is no automatic alternative rediscovery, second paired RTSP pull, or routing
integration. The caller alone transfers sinks after prepare() returns True.
The failover budget assumes a live paired GOP and the required audio track; a
failed paired source is not repaired here, and required audio is never dropped.
"""

from __future__ import annotations

import asyncio
import io
import time

from PIL import Image

from .aiport_flv import _STREAM_NAME_PLACEHOLDER, FlvStreamRelay, terminate_process
from .rtsp_guard import RtspOriginGuard

_MEDIA_STALL_SECONDS = 2.0


class ProfileRelay(FlvStreamRelay):
    """One optional profile, held from prepare until stop (including before commit).

    Construct without a destination; call prepare(timeout), then set_channel().
    On False the caller's paired relay/sinks are untouched. stop() is final: create
    a new instance for a subsequent control replacement. include_audio declares
    the required output contract, not a best-effort audio preference. fallback_only
    prepares that contract from the paired FLV subscription without any RTSP guard
    or alternate connection, including during preparation.
    """

    def __init__(
        self, *, paired_relay: FlvStreamRelay, width: int, height: int, fps: int,
        fallback_only: bool = False,
        **kwargs,
    ) -> None:
        if width <= 0 or height <= 0 or width % 2 or height % 2 or fps <= 0:
            raise ValueError("Profile requires positive even dimensions and positive fps")
        if kwargs.get("destination"):
            raise ValueError("Profile sinks must be attached after prepare")
        # Profile output clocks must never calibrate or replace paired event clocks.
        kwargs["camera_clock"] = False
        super().__init__(**kwargs)
        self.paired_relay = paired_relay
        self.width, self.height, self.fps = width, height, fps
        self.fallback_only = fallback_only
        self.fallback_active = fallback_only
        self._prepared = False
        self._preparing = False
        self._closed = False
        self._candidate_failed = False
        self._preparation_done = asyncio.Event()
        self._last_video_at = 0.0
        self._last_audio_at = 0.0
        self._prepared_avc_sequence: bytes | None = None

    @property
    def source_kind(self) -> str:
        return "fallback" if self.fallback_active else "profile"

    @property
    def has_local_consumers(self) -> bool:
        # Keep a prepared candidate alive while the caller decides whether to commit.
        return self._preparing or self._prepared or super().has_local_consumers

    def current_clocks(self) -> tuple[int, int]:
        return self.paired_relay.current_clocks()

    def set_channel(self, channel: str, destination: str, stream_name: str) -> bool:
        if not self._prepared or self._closed:
            raise RuntimeError("Profile must be prepared before attaching a sink")
        return super().set_channel(channel, destination, stream_name)

    def start(self) -> None:
        if not self._closed and (self._preparing or self._prepared):
            super().start()

    async def stop(self) -> None:
        self._closed = True
        self._preparation_done.set()
        await super().stop()

    async def prepare(self, timeout: float = 8.0) -> bool:
        """Bounded fresh AVC decode/size proof. Failure closes only this candidate."""
        if self._prepared:
            return not self._closed
        if self._closed or self._preparing:
            return False
        self._preparing = True
        self.start()
        try:
            async with asyncio.timeout(timeout):
                snapshot = await self.snapshot_keyframe_flv(timeout=timeout, max_age=1.0)
                avc_sequence = self._avc_sequence
                if snapshot is None or not await self._decode_matches(snapshot):
                    raise ValueError("Profile decode did not match dimensions")
                if avc_sequence != self._avc_sequence:
                    raise ValueError("Profile configuration changed during preparation")
                if self.include_audio and self._aac_sequence is None:
                    raise ValueError("Profile has no required AAC audio")
                if self._candidate_failed or time.monotonic() - self._last_video_at > 1.0:
                    raise ValueError("Profile stopped during preparation")
                self._prepared_avc_sequence = avc_sequence
                self._prepared = True
                return True
        except asyncio.CancelledError:
            await self.stop()
            raise
        except Exception:
            # Never retain decoder errors/URLs, and never mutate paired state.
            self.last_error = "Profile preparation failed"
            await self.stop()
            return False
        finally:
            self._preparing = False
            self._preparation_done.set()

    async def _decode_matches(self, snapshot: bytes) -> bool:
        proc = await asyncio.create_subprocess_exec(
            self.ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "1", "-f", "flv", "-i", "pipe:0", "-map", "0:v:0",
            "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(2.0):
                png, _ = await proc.communicate(snapshot)
            if proc.returncode != 0:
                return False
            with Image.open(io.BytesIO(png)) as image:
                if image.size != (self.width, self.height):
                    return False
                image.load()
                return True
        finally:
            await terminate_process(proc)

    def _publish_local(self, tag_type: int, standard_wire: bytes) -> None:
        if len(standard_wire) > 12:
            if tag_type == 9:
                if standard_wire[12] == 1:
                    self._last_video_at = time.monotonic()
                elif (
                    self._prepared and not self.fallback_active
                    and standard_wire[11:-4] != self._prepared_avc_sequence
                ):
                    # Do not advertise a new, unvalidated resolution to existing sinks.
                    raise ValueError("Profile AVC configuration changed")
            elif tag_type == 8 and standard_wire[12] == 1:
                self._last_audio_at = time.monotonic()
        super()._publish_local(tag_type, standard_wire)

    async def _watch_media(self) -> None:
        while True:
            now = time.monotonic()
            # Continuing audio cannot mask frozen video (or vice versa).
            if self._prepared and (
                now - self._last_video_at >= _MEDIA_STALL_SECONDS or (
                    self.include_audio and now - self._last_audio_at >= _MEDIA_STALL_SECONDS
                )
            ):
                raise TimeoutError("Profile media stalled")
            await asyncio.sleep(0.1)

    async def _guarded_candidate(self) -> None:
        async with RtspOriginGuard(self.rtsp_url) as guard:
            origin = self.rtsp_url
            self.rtsp_url = guard.url
            try:
                await super()._stream_once()
            finally:
                self.rtsp_url = origin

    async def _with_watchdog(self, stream) -> None:
        self._last_video_at = self._last_audio_at = time.monotonic()
        stream_task = asyncio.create_task(stream)
        watchdog = asyncio.create_task(self._watch_media())
        try:
            done, _ = await asyncio.wait(
                (stream_task, watchdog), return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                await task
        finally:
            for task in (stream_task, watchdog):
                task.cancel()
            await asyncio.gather(stream_task, watchdog, return_exceptions=True)

    async def _reset_all_sinks(self) -> None:
        # A failed candidate must not wait for a peer's TLS close_notify before
        # opening fallback. These sockets are being replaced, not reused.
        for sink in self._sinks.values():
            if sink.writer is not None and sink.writer.transport is not None:
                sink.writer.transport.abort()
        await super()._reset_all_sinks()

    async def _run_loop(self) -> None:
        if not self.fallback_only:
            try:
                await self._with_watchdog(self._guarded_candidate())
            except asyncio.CancelledError:
                raise
            except Exception:
                self.last_error = "Profile candidate unavailable"
            finally:
                self._candidate_failed = True
                self.running = False
                self._reset_local_media()
            await self._preparation_done.wait()
            if not self._prepared or self._stopped:
                return
        self.fallback_active = True
        self.avc_incompatible = False  # A candidate rejection does not reject local H.264.
        self.transcoding = False
        # Only the local fallback is retried. Never reconnect/discover a candidate.
        while not self._stopped:
            try:
                await self._with_watchdog(self._stream_fallback())
            except asyncio.CancelledError:
                raise
            except Exception:
                self.last_error = "Profile local fallback unavailable"
            finally:
                self.running = False
                self._reset_local_media()
            if not self._stopped:
                self.restarts += 1
                await asyncio.sleep(0.25)

    async def _stream_fallback(self) -> None:
        subscription = self.paired_relay.subscribe_local(video=True, audio=self.include_audio)
        args = [
            self.ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-probesize", "32768", "-analyzeduration", "0", "-f", "flv", "-i", "pipe:0",
            "-map", "0:v:0", "-vf", f"scale={self.width}:{self.height},fps={self.fps}",
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
            "-threads", "1", "-x264-params", "slices=1", "-pix_fmt", "yuv420p",
            "-bf", "0", "-g", str(self.fps), "-tag:v", "7",
        ]
        if self.include_audio:
            args.extend(["-map", "0:a:0", "-c:a", "aac", "-ar", "48000", "-ac", "1", "-b:a", "64k"])
        else:
            args.append("-an")
        args.extend([
            "-flush_packets", "1", "-f", "flv", "-flvflags", "no_duration_filesize",
            "-metadata", f"streamName={_STREAM_NAME_PLACEHOLDER}", "pipe:1",
        ])
        try:
            await self._stream_flv(args, local_subscription=subscription)
        finally:
            subscription.close()
