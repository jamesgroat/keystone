"""Network-only relay tests: no camera, DNS, or external network required."""

import asyncio
import base64
import hashlib
import shutil
import ssl
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit
from urllib.request import parse_http_list, parse_keqv_list

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from keystone import rtsp_guard
from keystone.rtsp_guard import RtspOriginGuard


@asynccontextmanager
async def listener(handler, **kwargs):
    tasks = set()
    writers = set()

    async def run(reader, writer):
        writers.add(writer)
        try:
            await handler(reader, writer)
        finally:
            writer.close()
            await writer.wait_closed()
            writers.discard(writer)

    def accept(reader, writer):
        task = asyncio.create_task(run(reader, writer))
        tasks.add(task)

    server = await asyncio.start_server(accept, "127.0.0.1", 0, **kwargs)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        server.close()
        for writer in writers:
            writer.close()
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        await server.wait_closed()
        errors = [result for result in results if isinstance(result, Exception)]
        assert not errors, "fake upstream failed"


async def request(writer, method, target, cseq=1, headers=None):
    values = {"CSeq": str(cseq), **(headers or {})}
    await rtsp_guard._send(writer, (f"{method} {target} RTSP/1.0", values, b""))


async def respond(writer, cseq=1, status="200 OK", headers=None, body=b""):
    values = {"CSeq": str(cseq), **(headers or {})}
    await rtsp_guard._send(writer, (f"RTSP/1.0 {status}", values, body))


async def connect(guard):
    return await asyncio.open_connection("127.0.0.1", urlsplit(guard.url).port)


def target(url):
    return url.replace("user:password@", "")


def digest(method, uri, *, qop=False):
    def md5(value):
        return hashlib.md5(value.encode(), usedforsecurity=False).hexdigest()

    ha1 = md5("user:camera:password")
    ha2 = md5(f"{method}:{uri}")
    middle = ":00000001:client:auth" if qop else ""
    response = md5(f"{ha1}:nonce{middle}:{ha2}")
    fields = f'username="user", realm="camera", nonce="nonce", uri="{uri}", response="{response}"'
    return "Digest " + fields + (', qop="auth", nc=00000001, cnonce="client"' if qop else "")


@pytest.mark.parametrize("auth", ["basic", "digest", "digest-qop"])
async def test_authenticated_stream_and_interleaving(auth):
    # RTP v2, dynamic H.264 payload type 96, followed by an IDR NAL.
    rtp = bytes.fromhex("806000010000000112345678658884")
    frame = b"$\x00" + len(rtp).to_bytes(2, "big") + rtp
    # RTCP v2 receiver report, no report blocks, SSRC 1.
    rtcp = b"$\x01\x00\x08" + bytes.fromhex("80c9000100000001")
    seen = []
    done = asyncio.Event()
    upstream = None

    async def camera(reader, writer):
        while len(seen) < 5:
            line, headers, body = await rtsp_guard._message(reader)
            method, uri, _ = line.split(" ")
            seen.append(method)
            assert uri.startswith(upstream)
            assert "127.0.0.1" in uri
            assert "@" not in uri
            if method == "DESCRIBE" and "authorization" not in headers:
                challenge = (
                    'Basic realm="camera"'
                    if auth == "basic"
                    else 'Digest realm="camera", nonce="nonce"'
                )
                await respond(
                    writer, headers["cseq"], "401 Unauthorized", {"WWW-Authenticate": challenge}
                )
                continue
            if method != "OPTIONS":
                actual = headers["authorization"]
                if auth == "basic":
                    assert actual == "Basic " + base64.b64encode(b"user:password").decode()
                else:
                    assert parse_keqv_list(parse_http_list(actual[7:])) == parse_keqv_list(
                        parse_http_list(digest(method, uri, qop=auth == "digest-qop")[7:])
                    )
            response_headers = {}
            body = b""
            if method == "DESCRIBE":
                response_headers = {
                    "Content-Base": upstream + "/",
                    "Content-Location": upstream,
                    "Content-Type": "application/sdp",
                }
                body = f"v=0\r\na=control:{upstream}\r\nm=video 0 RTP/AVP 96\r\na=control:{upstream}/track1\r\n".encode()
            if method == "SETUP":
                assert uri == upstream + "/track1"
                response_headers = {"Transport": headers["transport"], "Session": "session"}
            if method == "PLAY":
                response_headers = {"RTP-Info": f"url={upstream}/track1;seq=1"}
            await respond(writer, headers["cseq"], headers=response_headers, body=body)
        await rtsp_guard._send(writer, frame)
        assert await rtsp_guard._message(reader) == rtcp
        done.set()
        await reader.read()

    async with listener(camera) as port:
        upstream = f"rtsp://127.0.0.1:{port}/stream"
        async with RtspOriginGuard(upstream.replace("//", "//user:password@")) as guard:
            reader, writer = await connect(guard)
            local = target(guard.url)
            await request(writer, "OPTIONS", local)
            assert (await rtsp_guard._message(reader))[0] == "RTSP/1.0 200 OK"
            await request(writer, "DESCRIBE", local, 2)
            assert (await rtsp_guard._message(reader))[0] == "RTSP/1.0 401 Unauthorized"
            for cseq, method, uri in [
                (3, "DESCRIBE", local),
                (4, "SETUP", local + "/track1"),
                (5, "PLAY", local),
            ]:
                authorization = (
                    "Basic " + base64.b64encode(b"user:password").decode()
                    if auth == "basic"
                    else digest(method, uri, qop=auth == "digest-qop")
                )
                headers = {"Authorization": authorization}
                if method == "SETUP":
                    headers["Transport"] = "RTP/AVP/TCP;unicast;interleaved=0-1"
                await request(writer, method, uri, cseq, headers)
                _, headers, body = await rtsp_guard._message(reader)
                if method == "DESCRIBE":
                    assert headers["content-base"] == local + "/"
                    assert headers["content-location"] == local
                    assert f"a=control:{local}/track1".encode() in body
                    assert upstream.encode() not in body
                if method == "PLAY":
                    assert headers["rtp-info"] == f"url={local}/track1;seq=1"
            assert await rtsp_guard._message(reader) == frame
            await rtsp_guard._send(writer, rtcp)
            await asyncio.wait_for(done.wait(), 2)
            writer.close()
            await writer.wait_closed()
        assert not guard._tasks
    assert seen == ["OPTIONS", "DESCRIBE", "DESCRIBE", "SETUP", "PLAY"]


@pytest.mark.parametrize(
    "referral", ["redirect", "base", "location", "control", "rtp-info", "downgrade"]
)
async def test_foreign_referrals_never_reach_client_or_foreign_listener(referral):
    foreign_connections = []
    foreign_data = []

    async def foreign(reader, writer):
        foreign_connections.append(True)
        foreign_data.append(await reader.read(1024))

    async with listener(foreign) as foreign_port:
        foreign_url = f"rtsp://127.0.0.1:{foreign_port}/steal"

        async def camera(reader, writer):
            await rtsp_guard._message(reader)
            headers = {}
            body = b""
            status = "200 OK"
            if referral == "redirect":
                status = "302 Moved"
                headers["Location"] = foreign_url
            elif referral in {"base", "location", "downgrade"}:
                headers["Content-Base" if referral != "location" else "Content-Location"] = (
                    foreign_url.replace("rtsp:", "http:")
                    if referral == "downgrade"
                    else foreign_url
                )
            elif referral == "rtp-info":
                headers["RTP-Info"] = f"url={foreign_url};seq=1"
            else:
                headers["Content-Type"] = "application/sdp"
                body = f"v=0\r\na=control:{foreign_url}\r\n".encode()
            await respond(writer, status=status, headers=headers, body=body)
            await reader.read()

        async with listener(camera) as port:
            async with RtspOriginGuard(f"rtsp://user:password@127.0.0.1:{port}/stream") as guard:
                reader, writer = await connect(guard)
                await request(
                    writer,
                    "DESCRIBE",
                    target(guard.url),
                    headers={"Authorization": "Basic dXNlcjpwYXNzd29yZA=="},
                )
                assert await asyncio.wait_for(reader.read(), 2) == b""
                writer.close()
                await writer.wait_closed()
        assert not foreign_connections
        assert not foreign_data


@pytest.mark.parametrize("bad_target,bad_transport", [(True, False), (False, True)])
async def test_reject_untrusted_setup_and_udp(bad_target, bad_transport):
    received = []
    finished = asyncio.Event()

    async def camera(reader, writer):
        received.append(await reader.read())
        finished.set()

    async with listener(camera) as port:
        async with RtspOriginGuard(f"rtsp://127.0.0.1:{port}/stream") as guard:
            reader, writer = await connect(guard)
            uri = "rtsp://192.0.2.1/foreign" if bad_target else guard.url
            transport = (
                "RTP/AVP;unicast;client_port=10000-10001"
                if bad_transport
                else "RTP/AVP/TCP;unicast;interleaved=0-1"
            )
            await request(writer, "SETUP", uri, headers={"Transport": transport})
            assert await asyncio.wait_for(reader.read(), 2) == b""
            await asyncio.wait_for(finished.wait(), 2)
            writer.close()
            await writer.wait_closed()
    assert received == [b""]


async def test_rtsps_sends_tls_only_without_plaintext_retry():
    received = []

    async def camera(reader, writer):
        received.append(await reader.read(4096))

    async with listener(camera) as port:
        async with RtspOriginGuard(f"rtsps://127.0.0.1:{port}/stream") as guard:
            reader, writer = await connect(guard)
            await request(writer, "OPTIONS", guard.url)
            assert await asyncio.wait_for(reader.read(), 2) == b""
            writer.close()
            await writer.wait_closed()
    assert len(received) == 1
    assert received[0].startswith(b"\x16\x03")  # TLS ClientHello, never RTSP


async def test_rtsps_rejects_untrusted_certificate(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.now(UTC) - timedelta(days=1))
        .not_valid_after(datetime.now(UTC) + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert_file, key_file)
    connected = []

    async def camera(reader, writer):
        connected.append(True)

    async with listener(camera, ssl=tls) as port:
        async with RtspOriginGuard(f"rtsps://127.0.0.1:{port}/stream") as guard:
            reader, writer = await connect(guard)
            await request(writer, "OPTIONS", guard.url)
            assert await asyncio.wait_for(reader.read(), 2) == b""
            writer.close()
            await writer.wait_closed()
    assert connected == []


async def test_cancellation_reaps_connections_and_listener():
    connected = asyncio.Event()
    disconnected = asyncio.Event()

    async def camera(reader, writer):
        connected.set()
        assert await reader.read() == b""
        disconnected.set()

    async with listener(camera) as port:
        guard = RtspOriginGuard(f"rtsp://127.0.0.1:{port}/stream")
        entered = asyncio.Event()
        clients = []

        async def session():
            async with guard:
                clients.extend(await connect(guard))
                entered.set()
                await asyncio.Future()

        task = asyncio.create_task(session())
        await asyncio.wait_for(entered.wait(), 2)
        local_port = urlsplit(guard.url).port
        await asyncio.wait_for(connected.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        await asyncio.wait_for(disconnected.wait(), 2)
        assert not guard._tasks
        assert guard.url is None
        assert await asyncio.wait_for(clients[0].read(), 2) == b""
        clients[1].close()
        await clients[1].wait_closed()
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", local_port)


@pytest.mark.parametrize("auth", ["basic", "digest"])
async def test_real_ffmpeg_authentication(auth):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not installed")
    played = asyncio.Event()
    upstream = None

    async def camera(reader, writer):
        try:
            while True:
                line, headers, _ = await rtsp_guard._message(reader)
                method, uri, _ = line.split(" ")
                assert uri.startswith(upstream)
                if "authorization" not in headers:
                    challenge = (
                        'Basic realm="camera"'
                        if auth == "basic"
                        else 'Digest realm="camera", nonce="nonce"'
                    )
                    await respond(
                        writer, headers["cseq"], "401 Unauthorized", {"WWW-Authenticate": challenge}
                    )
                    continue
                authorization = headers["authorization"]
                if auth == "digest":
                    fields = parse_keqv_list(parse_http_list(authorization[7:]))
                    expected = parse_keqv_list(parse_http_list(digest(method, uri)[7:]))
                    assert fields["uri"] == uri
                    assert fields["response"] == expected["response"]
                else:
                    assert authorization == "Basic dXNlcjpwYXNzd29yZA=="
                response_headers, body = {}, b""
                if method == "DESCRIBE":
                    response_headers = {
                        "Content-Type": "application/sdp",
                        "Content-Base": upstream + "/",
                    }
                    body = (
                        f"v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=test\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=control:{upstream}/track1\r\n"
                    ).encode()
                elif method == "SETUP":
                    response_headers = {"Transport": headers["transport"], "Session": "session"}
                elif method == "PLAY":
                    response_headers = {"Session": "session"}
                await respond(writer, headers["cseq"], headers=response_headers, body=body)
                if method == "PLAY":
                    played.set()
        except asyncio.IncompleteReadError:
            pass

    async with listener(camera) as port:
        upstream = f"rtsp://127.0.0.1:{port}/stream"
        async with RtspOriginGuard(upstream.replace("//", "//user:password@")) as guard:
            process = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "quiet",
                "-rtsp_transport",
                "tcp",
                "-i",
                guard.url,
                "-f",
                "null",
                "-",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(played.wait(), 5)
            finally:
                if process.returncode is None:
                    process.kill()
                await process.wait()


async def test_cancel_before_relay_starts():
    class ImmediateCancellation(RtspOriginGuard):
        accepted = None

        def _accept(self, reader, writer):
            self.accepted = writer
            super()._accept(reader, writer)
            for task in self._tasks:
                task.cancel()

    async with ImmediateCancellation("rtsp://127.0.0.1:9/") as guard:
        reader, writer = await connect(guard)
        try:
            assert await asyncio.wait_for(reader.read(), 0.2) == b""
        finally:
            # Avoid hanging the reproduction itself if cancellation leaked it.
            guard.accepted.close()
            writer.close()
            await writer.wait_closed()


async def test_active_video_does_not_require_client_keepalive_each_deadline(monkeypatch):
    monkeypatch.setattr(rtsp_guard, "_TIMEOUT", 0.1)
    frame = b"$\x00\x00\x04data"

    async def camera(reader, writer):
        _, headers, _ = await rtsp_guard._message(reader)
        await respond(writer, headers["cseq"], headers={"Transport": headers["transport"]})
        _, headers, _ = await rtsp_guard._message(reader)
        await respond(writer, headers["cseq"])
        for _ in range(20):
            await rtsp_guard._send(writer, frame)
            await asyncio.sleep(0.01)
        await reader.read()

    async with listener(camera) as port:
        async with RtspOriginGuard(f"rtsp://127.0.0.1:{port}/") as guard:
            reader, writer = await connect(guard)
            try:
                await request(
                    writer,
                    "SETUP",
                    guard.url,
                    headers={"Transport": "RTP/AVP/TCP;unicast;interleaved=0-1"},
                )
                await rtsp_guard._message(reader)
                await request(writer, "PLAY", guard.url, 2)
                await rtsp_guard._message(reader)
                for _ in range(20):
                    assert await rtsp_guard._message(reader) == frame
            finally:
                writer.close()
                await writer.wait_closed()


async def test_cancel_during_listener_start_closes_socket(monkeypatch):
    servers = []
    original = asyncio.Server._start_serving

    def interrupt(server):
        original(server)
        servers.append(server)
        asyncio.current_task().cancel()

    monkeypatch.setattr(asyncio.Server, "_start_serving", interrupt)
    guard = RtspOriginGuard("rtsp://127.0.0.1:9/")
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(guard.__aenter__())
        assert servers and all(not server.is_serving() for server in servers)
    finally:
        for server in servers:
            server.close()
            await server.wait_closed()
