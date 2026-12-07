"""Opt-in route transactions; no network, camera table or media subprocesses."""
from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from keystone import aiport
from keystone.aiport import AiPortService
from keystone.aiport_onvif import StreamProfile
from keystone.config import AiPortConfig, Config, load_config

PAIRED = "rtsp://192.0.2.10/main"
PROFILE = StreamProfile("rtsp://192.0.2.10/sub", 640, 360, 25)


class FakeRelay:
    def __init__(self, **kwargs):
        self.rtsp_url = kwargs["rtsp_url"]
        self.local_wanted = kwargs.get("local_consumers_wanted", lambda: False)
        self.sinks = {}
        self.running = False
        self.bytes_sent = 0
        self.stopped = False
        self.avc_incompatible = False

    @property
    def has_local_consumers(self):
        return self.local_wanted()

    def start(self):
        self.running = True

    async def stop(self):
        self.stopped = True
        self.running = False
        self.sinks.clear()

    def set_channel(self, channel, destination, stream_name):
        self.sinks[channel] = (destination, stream_name)

    def remove_channel(self, channel):
        self.sinks.pop(channel, None)

    def channel_status(self):
        return {key: {"connected": True, "bytesSent": 12} for key in self.sinks}

    def current_clocks(self):
        return 123456, 789


class FakeProfileRelay(FakeRelay):
    prepare_hook = None
    created = []
    source_kind = "profile"

    def __init__(self, *, paired_relay, width, height, fps, **kwargs):
        super().__init__(**kwargs)
        self.paired = paired_relay
        self.format = (width, height, fps)
        self.fallback_only = kwargs.get("fallback_only", False)
        self.source_kind = "fallback" if self.fallback_only else "profile"
        self.created.append(self)

    async def prepare(self, timeout):
        assert timeout == 6.0
        if self.prepare_hook is not None:
            return await self.prepare_hook(self)
        return True


@pytest.fixture
async def service(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.onvif_streams = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=SimpleNamespace())
    monkeypatch.setattr(aiport, "FlvStreamRelay", FakeRelay)
    monkeypatch.setattr(aiport, "ProfileRelay", FakeProfileRelay)
    monkeypatch.setattr(FakeProfileRelay, "created", [])
    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", None)
    monkeypatch.setattr(svc, "_ensure_analyzer", lambda cam: None)
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(svc, "_relay_transcode_device", lambda: "")
    monkeypatch.setattr(aiport, "discover_stream_profiles", AsyncMock(return_value=[PROFILE]))
    yield svc
    await svc._clear_camera_pipelines()


async def pair(svc, device="GENERIC", **changes):
    result = await svc._dispatch_rpc("OnvifStreamControl", {
        "deviceID": device, "streaming": True, "streamUrl": PAIRED,
        "width": 1920, "height": 1080, "fps": 25, **changes,
    })
    assert result["status"] == "started"
    return svc._cameras[device]


def settings(*channels, device="GENERIC", close=False, destination=None):
    return {
        "deviceID": device,
        "video": {key: {"avSerializer": {
            "destinations": [destination or ("file:///dev/null" if close else "tcp://192.0.2.20:7550")],
            "parameters": {"streamName": key},
        }} for key in channels},
    }


def dimensions(result, channel):
    cfg = result["video"][channel]
    return cfg["width"], cfg["height"], cfg["fps"]


def test_flag_default_yaml_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("KEYSTONE_CONFIG", raising=False)
    assert AiPortConfig().onvif_streams is False
    monkeypatch.setenv("KEYSTONE_AIPORT_ONVIF_STREAMS", "true")
    assert load_config().aiport.onvif_streams is True
    monkeypatch.setenv("KEYSTONE_AIPORT_ONVIF_STREAMS", "false")
    assert load_config().aiport.onvif_streams is False
    path = tmp_path / "config.yaml"
    path.write_text('aiport:\n  onvif_streams: "false"\n')
    assert load_config(path, use_env=False).aiport.onvif_streams is False
    path.write_text("aiport:\n  onvif_streams: true\n")
    assert load_config(path, use_env=False).aiport.onvif_streams is True


async def test_default_off_never_discovers_or_changes_legacy_response(service):
    service.config.aiport.onvif_streams = False
    cam = await pair(service)
    response = await service._dispatch_rpc("ChangeVideoSettings", settings("video2", "video3"))
    assert cam.discovery_task is None and not cam.profile_relays
    aiport.discover_stream_profiles.assert_not_called()
    assert dimensions(response, "video2") == (1280, 720, 25)
    assert dimensions(response, "video3") == (640, 360, 25)
    assert set(cam.relay.sinks) == {"video2", "video3"}
    status = service.status()["pairedCameras"][0]["channels"]["video2"]
    assert (status["width"], status["height"], status["fps"], status["sourceKind"]) == (
        1920, 1080, 25, "paired",
    )


async def test_default_off_format_update_does_not_restart_shared_reader(service):
    service.config.aiport.onvif_streams = False
    cam = await pair(service)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    relay, generation = cam.relay, cam.pairing_generation
    updated = await pair(service, width=1280, height=720, fps=15)
    assert updated is cam and cam.relay is relay and not relay.stopped
    assert cam.pairing_generation == generation
    assert "video2" in relay.sinks
    assert (cam.width, cam.height, cam.fps) == (1280, 720, 15)
    aiport.discover_stream_profiles.assert_not_called()


async def test_ui_opt_out_before_scheduling_even_with_stream_url(service):
    await service._dispatch_rpc("UiStreamControl", {
        "deviceID": "GENERIC", "streaming": True, "streamUrl": PAIRED,
    })
    await asyncio.sleep(0)
    cam = service._cameras["GENERIC"]
    assert cam.discovery_task is None and not cam.onvif_streams
    aiport.discover_stream_profiles.assert_not_called()


@pytest.mark.parametrize("device", ["GENERIC", "UNLISTED_CAMERA"])
async def test_known_profile_fps_groups_requested_medium_low_and_status(service, device):
    cam = await pair(service, device, fps=15)
    inactive = await service._dispatch_rpc("ChangeVideoSettings", settings(device=device))
    assert dimensions(inactive, "video2") == dimensions(inactive, "video3") == (640, 360, 25)
    assert not cam.profile_relays and not cam.channels
    assert len(FakeProfileRelay.created) == 1 and FakeProfileRelay.created[0].stopped
    discovery = cam.discovery_task
    await pair(service, device, fps=15)
    assert cam.discovery_task is discovery
    aiport.discover_stream_profiles.assert_awaited_once()
    response = await service._dispatch_rpc(
        "ChangeVideoSettings", settings("video2", "video3", device=device)
    )
    extra, = cam.profile_relays.values()
    assert len(FakeProfileRelay.created) == 2  # query-only reader was released
    assert extra.paired is cam.relay
    assert cam.channel_relays["video2"] is cam.channel_relays["video3"] is extra
    assert extra.format == (640, 360, 25)
    assert dimensions(response, "video2") == dimensions(response, "video3") == extra.format
    assert dimensions(response, "video1") == (1920, 1080, 15)
    assert cam.relay.has_local_consumers  # fallback retains the shared reader
    cam.relay.bytes_sent, extra.bytes_sent = 10, 20
    status = service.status()["pairedCameras"][0]
    assert status["relayRunning"] and status["bytesSent"] == 30
    for channel in ("video2", "video3"):
        assert status["channels"][channel]["sourceKind"] == "profile"
        assert status["channels"][channel]["width"] == 640
    extra.source_kind = "fallback"
    assert service.status()["pairedCameras"][0]["channels"]["video2"]["sourceKind"] == "fallback"
    assert "rtsp://" not in json.dumps(status)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video2", device=device, close=True))
    assert not extra.stopped and set(extra.sinks) == {"video3"}
    await service._dispatch_rpc("ChangeVideoSettings", settings("video3", device=device, close=True))
    assert extra.stopped and not cam.profile_relays


@pytest.mark.parametrize("move_destination", [False, True])
async def test_failed_prepare_preserves_source_format_and_honors_destination(service, monkeypatch, move_destination):
    cam = await pair(service)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    old = cam.channel_relays["video2"]
    profile = cam.channel_profiles["video2"]
    advertised = dict(cam.advertised_profiles)
    cam.discovered_sources["video2"] = StreamProfile("rtsp://192.0.2.10/other", 320, 180, 12)

    async def fail(candidate):
        assert old.sinks["video2"] == ("tcp://192.0.2.20:7550", "video2")
        assert not old.stopped
        return False

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(fail))
    destination = "tcp://192.0.2.30:7550" if move_destination else "tcp://192.0.2.20:7550"
    stream_name = "replacement_ingest" if move_destination else "video2"
    payload = settings("video2", destination=destination)
    payload["video"]["video2"]["avSerializer"]["parameters"]["streamName"] = stream_name
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    await handle_settings(service, payload)
    service._send_msg.assert_awaited_once()
    response = service._send_msg.call_args.args[1]
    assert cam.advertised_profiles == advertised
    assert cam.channel_relays["video2"] is old and cam.channel_profiles["video2"] is profile
    assert response["video"]["video2"]["avSerializer"]["destinations"] == [destination]
    assert response["video"]["video2"]["avSerializer"]["parameters"]["streamName"] == stream_name
    assert cam.channels["video2"] == old.sinks["video2"] == (destination, stream_name)
    assert dimensions(response, "video2") == (640, 360, 25)
    assert FakeProfileRelay.created[-1].stopped
    assert "video2" in old.sinks and not old.stopped


@pytest.mark.parametrize("profile", [
    pytest.param(StreamProfile(PROFILE.url, 640, 360, 0), id="unknown-fps"),
    pytest.param(StreamProfile(PROFILE.url, 624, 351, 25), id="odd-height"),
    pytest.param(StreamProfile(PROFILE.url, 0, 360, 25), id="width-below-two"),
    pytest.param(StreamProfile(PROFILE.url, 640, 0, 25), id="height-below-two"),
])
async def test_ineligible_profile_uses_paired_without_constructing_candidate(service, monkeypatch, profile):
    monkeypatch.setattr(aiport, "discover_stream_profiles", AsyncMock(return_value=[profile]))
    constructor = Mock(side_effect=AssertionError("ineligible profile must not be constructed"))
    monkeypatch.setattr(aiport, "ProfileRelay", constructor)
    cam = await pair(service)
    response = await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    constructor.assert_not_called()
    assert cam.channel_relays["video2"] is cam.relay
    assert not cam.profile_relays
    assert dimensions(response, "video2") == (1920, 1080, 25)


async def test_ineligible_profile_retains_working_source_and_updates_destination(service, monkeypatch):
    cam = await pair(service)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    old, profile = cam.channel_relays["video2"], cam.channel_profiles["video2"]
    cam.discovered_sources["video2"] = StreamProfile("rtsp://192.0.2.10/other", 640, 360, 0)
    constructor = Mock(side_effect=AssertionError("ineligible profile must not be constructed"))
    monkeypatch.setattr(aiport, "ProfileRelay", constructor)
    response = await service._dispatch_rpc(
        "ChangeVideoSettings", settings("video2", destination="tcp://192.0.2.30:7550")
    )
    constructor.assert_not_called()
    assert cam.channel_relays["video2"] is old and cam.channel_profiles["video2"] is profile
    assert old.sinks["video2"] == cam.channels["video2"] == ("tcp://192.0.2.30:7550", "video2")
    assert dimensions(response, "video2") == (640, 360, 25)
    assert not old.stopped


async def test_constructor_failure_preserves_working_source_and_honors_destination(service, monkeypatch):
    cam = await pair(service)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    old, profile = cam.channel_relays["video2"], cam.channel_profiles["video2"]
    cam.discovered_sources["video2"] = StreamProfile("rtsp://192.0.2.10/other", 320, 180, 12)

    def fail(**kwargs):
        assert old.sinks["video2"] == ("tcp://192.0.2.20:7550", "video2")
        assert not old.stopped
        raise ValueError("candidate construction failed")

    constructor = Mock(side_effect=fail)
    monkeypatch.setattr(aiport, "ProfileRelay", constructor)
    payload = settings("video2", destination="tcp://192.0.2.30:7550")
    payload["video"]["video2"]["avSerializer"]["parameters"]["streamName"] = "new_ingest"
    response = await service._dispatch_rpc("ChangeVideoSettings", payload)
    constructor.assert_called_once()
    assert cam.channel_relays["video2"] is old and cam.channel_profiles["video2"] is profile
    assert old.sinks["video2"] == cam.channels["video2"] == ("tcp://192.0.2.30:7550", "new_ingest")
    assert response["video"]["video2"]["avSerializer"]["destinations"] == ["tcp://192.0.2.30:7550"]
    assert response["video"]["video2"]["avSerializer"]["parameters"]["streamName"] == "new_ingest"
    assert dimensions(response, "video2") == (640, 360, 25)
    assert len(cam.profile_relays) == 1 and not old.stopped


async def test_prepare_timeout_without_old_route_reports_paired(service, monkeypatch):
    cam = await pair(service)

    async def timeout(candidate):
        await asyncio.Event().wait()

    original_timeout = asyncio.timeout
    monkeypatch.setattr(aiport.asyncio, "timeout", lambda seconds: original_timeout(0.01 if seconds == 6.0 else seconds))
    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(timeout))
    result = await service._dispatch_rpc("ChangeVideoSettings", settings("video3"))
    assert dimensions(result, "video3") == (1920, 1080, 25)
    assert cam.channel_relays["video3"] is cam.relay
    assert FakeProfileRelay.created[-1].stopped


async def test_discovery_timeout_pins_paired_until_reply_bearing_renegotiation(service, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def discover(*args, **kwargs):
        entered.set()
        await release.wait()
        return [PROFILE]

    monkeypatch.setattr(aiport, "discover_stream_profiles", discover)
    cam = await pair(service)
    await entered.wait()  # discovery's real five-second bound is already installed
    original_timeout = asyncio.timeout
    monkeypatch.setattr(aiport.asyncio, "timeout", lambda seconds: original_timeout(0.01 if seconds == 5.0 else seconds))
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    await handle_settings(service, settings("video2", "video3"))
    response = service._send_msg.call_args.args[1]
    assert dimensions(response, "video2") == (1920, 1080, 25)
    assert dimensions(response, "video3") == (1920, 1080, 25)
    release.set()
    await cam.discovery_task
    assert cam.discovered_sources
    assert cam.channel_relays["video2"] is cam.channel_relays["video3"] is cam.relay
    query = await service._dispatch_rpc("ChangeVideoSettings", settings(), response_expected=False)
    assert dimensions(query, "video2") == (1920, 1080, 25)
    await handle_settings(service, settings("video2"), response_expected=False)
    service._send_msg.assert_awaited_once()
    assert cam.channel_relays["video2"] is cam.relay
    assert not FakeProfileRelay.created
    applied = await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    assert dimensions(applied, "video2") == (640, 360, 25)
    assert dimensions(applied, "video3") == (1920, 1080, 25)
    assert cam.channel_relays["video3"] is cam.relay


@pytest.mark.parametrize("mutation", ["re-pair", "format", "audio", "url"])
async def test_waiting_request_rejects_pairing_change_including_same_object(service, monkeypatch, mutation):
    entered = asyncio.Event()

    async def discover(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "discover_stream_profiles", discover)
    cam = await pair(service)
    await entered.wait()
    request = asyncio.create_task(service._dispatch_rpc("ChangeVideoSettings", settings("video2")))
    await asyncio.sleep(0)
    if mutation == "re-pair":
        await service._dispatch_rpc("OnvifStreamControl", {"deviceID": "GENERIC", "streaming": False})
        new = await pair(service)
        assert new is not cam
    else:
        changes = {"format": {"width": 1280}, "audio": {"audio": False}, "url": {"streamUrl": "rtsp://192.0.2.10/new"}}
        new = await pair(service, **changes[mutation])
        assert new is cam and new.pairing_generation > 0
    result = await request
    assert result == {"status": "error", "description": "camera pairing changed"}
    assert not new.channels and not new.profile_relays


async def test_high_open_close_never_changes_shared_reader_clocks_or_audio(service):
    cam = await pair(service)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    cam.audio_vad_task = asyncio.create_task(asyncio.Event().wait())
    main, audio_task = cam.relay, cam.audio_vad_task
    clocks = service._camera_clocks(cam, 0)
    sync_count = service._sync_audio_vad.await_count
    await service._dispatch_rpc("ChangeVideoSettings", settings("video1"))
    await service._dispatch_rpc("ChangeVideoSettings", settings("video1", close=True))
    assert cam.relay is main and cam.audio_vad_task is audio_task
    assert not main.stopped and service._camera_clocks(cam, 0) == clocks
    assert service._sync_audio_vad.await_count == sync_count
    assert cam.channel_relays["video2"] is not main


async def test_cancel_prepare_stops_candidate_and_keeps_old_sink(service, monkeypatch):
    cam = await pair(service)
    cam.discovered_sources.clear()
    await cam.discovery_task
    cam.discovered_sources.clear()
    await service._dispatch_rpc("ChangeVideoSettings", settings("video1", "video2", "video3"))
    advertised = dict(cam.advertised_profiles)
    cam.discovered_sources["video2"] = PROFILE
    cam.discovered_sources["video3"] = StreamProfile("rtsp://192.0.2.10/other", 320, 180, 12)
    entered = asyncio.Event()

    async def prepare(candidate):
        if candidate.rtsp_url == PROFILE.url:
            return True
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(prepare))
    payload = settings("video2", "video3")
    payload["video"]["video1"] = settings("video1", close=True)["video"]["video1"]
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    request = asyncio.create_task(handle_settings(service, payload))
    await entered.wait()
    request.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await request
    assert len(FakeProfileRelay.created) == 2
    assert all(relay.stopped for relay in FakeProfileRelay.created)
    assert not cam.profile_relays and set(cam.relay.sinks) == {"video1", "video2", "video3"}
    assert all(relay is cam.relay for relay in cam.channel_relays.values())
    assert cam.advertised_profiles == advertised
    service._send_msg.assert_not_awaited()


async def test_teardown_cancels_discovery_and_extras_preserves_other_camera(service):
    cam = await pair(service)
    other = await pair(service, "OTHER")
    await service._dispatch_rpc("ChangeVideoSettings", settings("video2"))
    extra, = cam.profile_relays.values()
    cam.discovery_task = asyncio.create_task(asyncio.Event().wait())
    discovery, main = cam.discovery_task, cam.relay
    await service._dispatch_rpc("OnvifStreamControl", {"deviceID": "GENERIC", "streaming": False})
    assert discovery.cancelled() and extra.stopped and main.stopped
    assert not cam.profile_relays and not cam.channel_relays and cam.discovery_task is None
    assert not cam.advertised_profiles
    assert service._cameras["OTHER"] is other and not other.relay.stopped


async def handle_settings(service, payload, *, response_expected=True):
    return await service._handle_msg({
        "functionName": "ChangeVideoSettings", "messageId": 17,
        "responseExpected": response_expected, "payload": payload,
    }, service._state_epoch, service._adoption_generation)


async def test_reply_bearing_fps_handshake_validates_before_send_then_one_way_honors_table(service, monkeypatch):
    medium = StreamProfile("rtsp://192.0.2.10/medium", 1280, 720, 15)
    monkeypatch.setattr(aiport, "discover_stream_profiles", AsyncMock(return_value=[medium, PROFILE]))
    cam = await pair(service, fps=20)
    validated = []

    async def prepare(candidate):
        validated.append(candidate.format)
        return True

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(prepare))
    replies = []

    async def send(fn, reply, **kwargs):
        assert fn == "ChangeVideoSettings"
        assert kwargs == {"response_expected": False, "in_response_to": 17}
        assert sorted(validated) == [(640, 360, 25), (1280, 720, 15)]
        assert dimensions(reply, "video1") == (1920, 1080, 20)
        assert dimensions(reply, "video2") == (1280, 720, 15)
        assert dimensions(reply, "video3") == (640, 360, 25)
        # Validation-only readers have been reaped before the transport replies.
        assert not cam.channels and not cam.profile_relays
        assert all(relay.stopped and not relay.sinks for relay in FakeProfileRelay.created)
        replies.append(reply)
        return 1

    monkeypatch.setattr(service, "_send_msg", AsyncMock(side_effect=send))
    await handle_settings(service, {
        "deviceID": "GENERIC", "video": {key: {"fps": 20} for key in ("video1", "video2", "video3")},
    })
    assert len(FakeProfileRelay.created) == 2 and len(replies) == 1
    pinned = dict(cam.advertised_profiles)
    # Neither changed nor newly discovered sources can rewrite a one-way contract.
    cam.discovered_sources = {"video2": StreamProfile("rtsp://192.0.2.10/late", 320, 180, 10)}
    await handle_settings(service, settings("video1", "video2", "video3"), response_expected=False)
    service._send_msg.assert_awaited_once()
    assert cam.advertised_profiles == pinned
    assert cam.channel_relays["video1"] is cam.relay
    for channel in ("video2", "video3"):
        relay = cam.channel_relays[channel]
        assert relay.rtsp_url == pinned[channel].url
        assert relay.format == dimensions(replies[0], channel)
        assert relay.sinks[channel] == cam.channels[channel]
    assert len(FakeProfileRelay.created) == 4


async def test_one_way_without_negotiation_ignores_discovered_profiles(service, monkeypatch):
    cam = await pair(service)
    await cam.discovery_task
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    await handle_settings(service, settings("video2", "video3"), response_expected=False)
    assert cam.channel_relays["video2"] is cam.channel_relays["video3"] is cam.relay
    assert not cam.advertised_profiles and not FakeProfileRelay.created
    service._send_msg.assert_not_awaited()


async def test_close_reopen_pinned_format_uses_ready_checked_paired_only_fallback(service, monkeypatch):
    cam = await pair(service)
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    await handle_settings(service, {"deviceID": "GENERIC", "video": {"video3": {"fps": 20}}})
    reply = service._send_msg.call_args.args[1]
    pinned = dict(cam.advertised_profiles)
    await handle_settings(service, settings("video2", "video3"), response_expected=False)
    old, = cam.profile_relays.values()
    assert cam.channel_relays["video2"] is cam.channel_relays["video3"] is old
    await handle_settings(service, settings("video2", "video3", close=True), response_expected=False)
    assert old.stopped and not cam.profile_relays and not cam.channel_relays
    assert cam.advertised_profiles == pinned

    prepared = []

    async def fail_alternate(candidate):
        assert not candidate.sinks
        prepared.append(candidate)
        return candidate.fallback_only

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(fail_alternate))
    await handle_settings(service, settings("video2", "video3"), response_expected=False)
    alternate, fallback = prepared
    assert alternate.stopped and not fallback.stopped and fallback.fallback_only
    assert fallback.paired is cam.relay
    assert cam.channel_relays["video2"] is cam.channel_relays["video3"] is fallback
    assert fallback.format == dimensions(reply, "video2") == dimensions(reply, "video3")
    assert cam.advertised_profiles == pinned
    assert len(cam.profile_relays) == 1
    service._send_msg.assert_awaited_once()
    await handle_settings(service, settings("video2", "video3", close=True), response_expected=False)
    assert fallback.stopped and not cam.profile_relays
    assert cam.advertised_profiles == pinned


async def test_both_reopen_preparations_fail_never_emit_high_and_preserve_transaction(service, monkeypatch):
    cam = await pair(service)
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    await handle_settings(service, {"deviceID": "GENERIC", "video": {"video3": {"fps": 20}}})
    pinned = dict(cam.advertised_profiles)
    await handle_settings(service, settings("video1"), response_expected=False)
    main = cam.relay
    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(AsyncMock(return_value=False)))
    payload = settings("video3")
    payload["video"]["video1"] = settings("video1", close=True)["video"]["video1"]
    await handle_settings(service, payload, response_expected=False)
    assert set(cam.channels) == set(main.sinks) == {"video1"}
    assert cam.channel_relays == {"video1": main}
    assert cam.advertised_profiles == pinned and not cam.profile_relays
    assert all(relay.stopped for relay in FakeProfileRelay.created)
    assert FakeProfileRelay.created[-1].fallback_only
    service._send_msg.assert_awaited_once()  # failed one-way routing still sends no reply


@pytest.mark.parametrize("stale", ["adoption", "epoch"])
async def test_stale_prepared_negotiation_reaps_candidates_and_preserves_old_route(service, monkeypatch, stale):
    cam = await pair(service)
    await cam.discovery_task
    cam.discovered_sources.clear()
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    await handle_settings(service, settings("video1", "video2", "video3"))
    pinned, main = dict(cam.advertised_profiles), cam.relay
    cam.discovered_sources = {
        "video2": PROFILE,
        "video3": StreamProfile("rtsp://192.0.2.10/other", 320, 180, 12),
    }
    entered, release = asyncio.Event(), asyncio.Event()

    async def prepare(candidate):
        if candidate.rtsp_url != PROFILE.url:
            entered.set()
            await release.wait()
        return True

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(prepare))
    payload = settings("video2", "video3")
    payload["video"]["video1"] = settings("video1", close=True)["video"]["video1"]
    request = asyncio.create_task(handle_settings(service, payload))
    await entered.wait()
    if stale == "adoption":
        service._adoption_generation += 1
    else:
        service._state_epoch += 1
    release.set()
    await request
    assert service._send_msg.call_args.args[1]["status"] == "error"
    assert len(FakeProfileRelay.created) == 2
    assert all(relay.stopped for relay in FakeProfileRelay.created)
    assert not cam.profile_relays and set(main.sinks) == {"video1", "video2", "video3"}
    assert all(relay is main for relay in cam.channel_relays.values())
    assert cam.advertised_profiles == pinned


async def test_reply_precedes_commit_and_cancelled_old_relay_retirement(service, monkeypatch):
    cam = await pair(service)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video3"))
    old = cam.channel_relays["video3"]
    previous = dict(cam.advertised_profiles)
    replacement = StreamProfile("rtsp://192.0.2.10/medium", 1280, 720, 15)
    cam.discovered_sources["video3"] = replacement
    retiring, release = asyncio.Event(), asyncio.Event()
    delivered = []
    stop = old.stop

    async def send(fn, reply, **kwargs):
        assert cam.settings_lock.locked()
        assert not service._cameras_lock.locked()
        assert cam.advertised_profiles == previous
        assert cam.channel_relays["video3"] is old and "video3" in old.sinks
        assert dimensions(reply, "video3") == (1280, 720, 15)
        assert reply["video"]["video3"]["avSerializer"]["destinations"] == ["tcp://192.0.2.30:7550"]
        delivered.append(reply)
        return 1

    async def retire():
        # The reply and synchronous route/table commit must precede teardown.
        assert len(delivered) == 1
        assert cam.advertised_profiles["video3"] == replacement
        assert cam.channel_relays["video3"] is not old and "video3" not in old.sinks
        retiring.set()
        await release.wait()
        await stop()

    monkeypatch.setattr(service, "_send_msg", AsyncMock(side_effect=send))
    monkeypatch.setattr(old, "stop", retire)
    request = asyncio.create_task(handle_settings(
        service, settings("video3", destination="tcp://192.0.2.30:7550"),
    ))
    try:
        await asyncio.wait_for(retiring.wait(), 1.0)
        request.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    service._send_msg.assert_awaited_once()
    active = cam.channel_relays["video3"]
    assert active.format == dimensions(delivered[0], "video3")
    assert cam.advertised_profiles["video3"] == replacement
    assert old.stopped and old not in cam.profile_relays.values()
    assert not active.stopped and set(active.sinks) == {"video3"}


@pytest.mark.parametrize("failure", ["cancel", "zero", "error"])
async def test_failed_precommit_reply_preserves_old_contract_route_and_reaps_candidate(service, monkeypatch, failure):
    cam = await pair(service)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video3"))
    old = cam.channel_relays["video3"]
    previous = dict(cam.advertised_profiles)
    channels = dict(cam.channels)
    cam.discovered_sources["video3"] = StreamProfile("rtsp://192.0.2.10/medium", 1280, 720, 15)
    sending, release = asyncio.Event(), asyncio.Event()

    async def send(fn, reply, **kwargs):
        assert cam.settings_lock.locked()
        assert not service._cameras_lock.locked()
        assert dimensions(reply, "video3") == (1280, 720, 15)
        sending.set()
        await release.wait()
        if failure == "error":
            raise ConnectionError("test reply failure")
        return 0

    monkeypatch.setattr(service, "_send_msg", AsyncMock(side_effect=send))
    request = asyncio.create_task(handle_settings(
        service, settings("video3", destination="tcp://192.0.2.30:7550"),
    ))
    try:
        await asyncio.wait_for(sending.wait(), 1.0)
        candidate = FakeProfileRelay.created[-1]
        assert not candidate.stopped and not candidate.sinks
        assert cam.advertised_profiles == previous and cam.channels == channels
        assert cam.channel_relays["video3"] is old and "video3" in old.sinks
        if failure == "cancel":
            request.cancel()
        else:
            release.set()
        if failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await request
        else:
            await request
        service._send_msg.assert_awaited_once()  # no second success/error frame
        assert cam.advertised_profiles == previous and cam.channels == channels
        assert cam.channel_relays["video3"] is old and old.sinks["video3"] == channels["video3"]
        assert not old.stopped and candidate.stopped
        assert set(cam.profile_relays.values()) == {old}
    finally:
        release.set()
        if not request.done():
            request.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await request


@pytest.mark.parametrize("blocked_stage", ["prepare", "send", "retire"])
async def test_independent_cameras_reply_and_commit_while_peer_transaction_waits(service, monkeypatch, blocked_stage):
    first = await pair(service, "FIRST")
    other = await pair(service, "OTHER")
    await asyncio.gather(first.discovery_task, other.discovery_task)
    other_main = other.relay
    entered, release = asyncio.Event(), asyncio.Event()
    if blocked_stage == "retire":
        await service._dispatch_rpc("ChangeVideoSettings", settings("video3", device="FIRST"))
        old = first.channel_relays["video3"]
        first.discovered_sources["video3"] = StreamProfile("rtsp://192.0.2.10/medium", 1280, 720, 15)
        stop = old.stop

        async def retire():
            assert first.settings_lock.locked() and not service._cameras_lock.locked()
            entered.set()
            await release.wait()
            await stop()

        monkeypatch.setattr(old, "stop", retire)

    async def prepare(candidate):
        cam = first if candidate.paired is first.relay else other
        assert cam.settings_lock.locked() and not service._cameras_lock.locked()
        if cam is first and blocked_stage == "prepare":
            entered.set()
            await release.wait()
        return True

    delivered = {}

    async def send(fn, reply, **kwargs):
        cam = service._cameras[reply["deviceID"]]
        assert cam.settings_lock.locked() and not service._cameras_lock.locked()
        if cam is first and blocked_stage == "send":
            entered.set()
            await release.wait()
        delivered[cam.device_id] = reply
        return 1

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(prepare))
    monkeypatch.setattr(service, "_send_msg", AsyncMock(side_effect=send))
    tasks = [asyncio.create_task(handle_settings(service, settings("video3", device="FIRST")))]
    try:
        await asyncio.wait_for(entered.wait(), 2)
        tasks.append(asyncio.create_task(handle_settings(service, settings("video3", device="OTHER"))))
        await asyncio.wait_for(tasks[1], 2)
        # This ordering, not a guessed controller deadline, proves independence.
        assert not release.is_set() and not tasks[0].done()
        assert other.channel_relays["video3"].format == dimensions(delivered["OTHER"], "video3")
        assert other.advertised_profiles["video3"] == PROFILE
        assert other.relay is other_main and not other_main.stopped
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    for task in tasks:
        task.result()
    assert first.channel_relays["video3"].format == dimensions(delivered["FIRST"], "video3")
    assert other.relay is other_main and not other_main.stopped
    if blocked_stage == "retire":
        assert old.stopped and old not in first.profile_relays.values()
    assert service._send_msg.await_count == 2


async def test_same_camera_query_and_one_way_update_serialize_on_pinned_contract(service, monkeypatch):
    cam = await pair(service)
    preparing, release, updating = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def prepare(candidate):
        assert cam.settings_lock.locked() and not service._cameras_lock.locked()
        preparing.set()
        await release.wait()
        return True

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(prepare))
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    query = asyncio.create_task(handle_settings(service, {
        "deviceID": "GENERIC", "video": {key: {"fps": 20} for key in ("video1", "video2", "video3")},
    }))
    tasks = [query]

    async def update():
        updating.set()
        await handle_settings(service, settings("video3"), response_expected=False)

    try:
        await asyncio.wait_for(preparing.wait(), 2)
        tasks.append(asyncio.create_task(update()))
        await asyncio.wait_for(updating.wait(), 2)
        assert not tasks[1].done() and not cam.channels and not cam.advertised_profiles
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 2)
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    service._send_msg.assert_awaited_once()
    reply = service._send_msg.call_args.args[1]
    assert cam.advertised_profiles["video3"] == PROFILE
    assert cam.channel_relays["video3"].format == dimensions(reply, "video3")
    assert len(FakeProfileRelay.created) == 2 and FakeProfileRelay.created[0].stopped
    assert set(cam.channel_relays["video3"].sinks) == {"video3"}


@pytest.mark.parametrize("mutation,cancel_waiter", [
    ("reconfigure", False), ("unpair", False), ("unpair", True), ("reset", False),
])
async def test_teardown_waits_for_camera_transaction_without_corrupting_replacement(
    service, monkeypatch, mutation, cancel_waiter,
):
    cam = await pair(service, "FIRST")
    other = await pair(service, "OTHER")
    await asyncio.gather(cam.discovery_task, other.discovery_task)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video1", device="FIRST"), response_expected=False)
    await service._dispatch_rpc("ChangeVideoSettings", settings("video1", device="OTHER"), response_expected=False)
    main, other_main, generation = cam.relay, other.relay, cam.pairing_generation
    preparing, release, stopping = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def prepare(candidate):
        assert candidate.paired is main and cam.settings_lock.locked()
        preparing.set()
        await release.wait()
        return True

    stop = service._stop_camera_pipelines

    async def stop_camera(camera):
        if camera is cam:
            stopping.set()
        await stop(camera)  # Keep the actual per-camera teardown/ownership path.

    monkeypatch.setattr(FakeProfileRelay, "prepare_hook", staticmethod(prepare))
    monkeypatch.setattr(service, "_stop_camera_pipelines", stop_camera)
    monkeypatch.setattr(service, "_send_msg", AsyncMock(return_value=1))
    negotiation = asyncio.create_task(handle_settings(service, settings("video3", device="FIRST")))
    tasks = [negotiation]
    try:
        await asyncio.wait_for(preparing.wait(), 2)
        candidate = FakeProfileRelay.created[-1]
        if mutation == "reconfigure":
            operation = asyncio.create_task(pair(service, "FIRST", streamUrl="rtsp://192.0.2.10/new", width=1280, height=720))
        elif mutation == "unpair":
            operation = asyncio.create_task(service._dispatch_rpc("OnvifStreamControl", {
                "deviceID": "FIRST", "streaming": False,
            }))
        else:
            operation = asyncio.create_task(service._handle_msg({
                "functionName": "factoryReset", "messageId": 99, "responseExpected": True,
            }, service._state_epoch, service._adoption_generation))
        tasks.append(operation)
        await asyncio.wait_for(stopping.wait(), 2)
        assert not operation.done() and cam.settings_lock.locked()
        assert cam.pairing_generation == generation and not main.stopped
        assert not candidate.stopped and not candidate.sinks
        retirement = service._retiring_tasks.get(id(cam))
        if mutation != "reconfigure":
            assert retirement is not None and not retirement.done()
            replacement = await pair(service, "FIRST", streamUrl="rtsp://192.0.2.10/new", width=1280, height=720)
            assert replacement is not cam and replacement.settings_lock is not cam.settings_lock
            replacement_main = replacement.relay
            if mutation == "reset":
                other = await pair(service, "OTHER")
            if cancel_waiter:
                operation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await operation
                assert service._retiring_cameras[id(cam)] is cam and not retirement.done()
        release.set()
        await asyncio.wait_for(negotiation, 2)
        if not cancel_waiter:
            await asyncio.wait_for(operation, 2)
        if retirement is not None:
            await asyncio.wait_for(asyncio.shield(retirement), 2)
        updated = service._cameras["FIRST"]
        assert updated.stream_url == "rtsp://192.0.2.10/new"
        assert updated.width == 1280 and updated.height == 720
        assert not updated.profile_relays and not updated.advertised_profiles
        assert not updated.channel_relays and not updated.channel_profiles
        assert candidate.stopped and main.stopped
        assert updated.relay is not main and not updated.relay.stopped
        if mutation == "reconfigure":
            assert updated is cam and cam.pairing_generation > generation
        else:
            assert updated is replacement and updated.relay is replacement_main
            assert not cam.profile_relays and not cam.advertised_profiles
            assert id(cam) not in service._retiring_cameras
        if mutation == "reset":
            assert other_main.stopped  # Reset legitimately retires every old camera.
            assert other.relay is not other_main and not other.relay.stopped
        else:
            assert other.relay is other_main and not other_main.stopped
        assert not service._cameras_lock.locked() and not cam.settings_lock.locked()
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
