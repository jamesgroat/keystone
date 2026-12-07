"""Origin-bound RTSP/TCP relay for untrusted discovery results.

Use ``async with RtspOriginGuard(url) as guard`` and pass ``guard.url`` to
FFmpeg with ``-rtsp_transport tcp``. The URL must contain a literal IP (no DNS).
RTSPS is verified with the system trust store, never retried in plaintext.
Credentials stay in the local URL; Digest is re-signed for the upstream URI.
Only FFmpeg's MD5/MD5-sess Digest and Basic authentication are supported.
"""

import asyncio
import hashlib
import ipaddress
import re
import ssl
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import parse_http_list, parse_keqv_list

_MAX_HEADER = 16384
_MAX_BODY = 1024 * 1024
_MAX_CONNECTIONS = 4
_TIMEOUT = 30
_METHODS = {
    "OPTIONS",
    "DESCRIBE",
    "SETUP",
    "PLAY",
    "PAUSE",
    "TEARDOWN",
    "GET_PARAMETER",
    "SET_PARAMETER",
}


def _origin(url):
    if url.scheme not in {"rtsp", "rtsps"} or not url.hostname or url.fragment:
        raise ValueError
    return (
        url.scheme,
        ipaddress.ip_address(url.hostname),
        url.port or (322 if url.scheme == "rtsps" else 554),
    )


def _digest(authorization, method, target, username, password):
    """Re-sign rather than forwarding a Digest hash of the loopback URI."""
    if authorization.startswith("Basic "):
        return authorization
    if not authorization.startswith("Digest ") or username is None:
        raise ValueError
    fields = parse_keqv_list(parse_http_list(authorization[7:]))
    if (
        fields.get("username") != username
        or not {"realm", "nonce", "uri", "response"} <= fields.keys()
    ):
        raise ValueError
    algorithm = fields.get("algorithm", "MD5")
    if algorithm not in {"MD5", "MD5-sess"}:
        raise ValueError
    if set(fields) - {
        "username",
        "realm",
        "nonce",
        "uri",
        "response",
        "algorithm",
        "qop",
        "nc",
        "cnonce",
        "opaque",
    }:
        raise ValueError

    def md5(value):
        return hashlib.md5(value.encode(), usedforsecurity=False).hexdigest()

    ha1 = md5(f"{username}:{fields['realm']}:{password}")
    if algorithm == "MD5-sess":
        ha1 = md5(f"{ha1}:{fields['nonce']}:{fields['cnonce']}")
    ha2 = md5(f"{method}:{target}")
    if "qop" in fields:
        if fields["qop"] != "auth" or not re.fullmatch(r"[0-9a-fA-F]{8}", fields.get("nc", "")):
            raise ValueError
        response = md5(f"{ha1}:{fields['nonce']}:{fields['nc']}:{fields['cnonce']}:auth:{ha2}")
    else:
        response = md5(f"{ha1}:{fields['nonce']}:{ha2}")
    fields.update(uri=target, response=response)
    # No quoted-string escapes from the peer may become new header syntax.
    if any(any(c in value for c in '\\"\r\n') for value in fields.values()):
        raise ValueError
    tokens = {"algorithm", "qop", "nc"}
    return "Digest " + ", ".join(
        f"{key}={value}" if key in tokens else f'{key}="{value}"' for key, value in fields.items()
    )


def _channels(transport):
    # No alternatives, UDP, multicast, destination, or server-selected endpoints.
    match = re.fullmatch(
        r"RTP/AVP/TCP;unicast;interleaved=(\d{1,3})-(\d{1,3})(?:;ssrc=[0-9a-fA-F]+)?(?:;mode=\"?PLAY\"?)?",
        transport,
        re.IGNORECASE,
    )
    if not match:
        raise ValueError
    first, second = map(int, match.groups())
    if second != first + 1 or second > 255:
        raise ValueError
    return {first, second}


async def _message(reader, *, allow_idle=False):
    """Return an RTSP message or a single bounded interleaved frame."""
    async with asyncio.timeout(None if allow_idle else _TIMEOUT):
        first = await reader.readexactly(1)
    async with asyncio.timeout(_TIMEOUT):
        if first == b"$":
            header = await reader.readexactly(3)
            return first + header + await reader.readexactly(int.from_bytes(header[1:], "big"))
        raw = first + await reader.readuntil(b"\r\n\r\n")
        if len(raw) > _MAX_HEADER:
            raise ValueError
        lines = raw[:-4].decode("ascii").split("\r\n")
        if any(any(ord(c) < 32 or ord(c) == 127 for c in line) for line in lines):
            raise ValueError
        headers = {}
        for line in lines[1:]:
            name, value = line.split(":", 1)
            if not re.fullmatch(r"[A-Za-z0-9-]+", name) or name.lower() in headers:
                raise ValueError
            value = value.strip()
            headers[name.lower()] = value
        length = headers.get("content-length", "0")
        if not length.isascii() or not length.isdecimal() or int(length) > _MAX_BODY:
            raise ValueError
        return lines[0], headers, await reader.readexactly(int(length))


async def _send(writer, message):
    if not isinstance(message, bytes):
        line, headers, body = message
        headers["content-length"] = str(len(body))
        message = (
            line
            + "\r\n"
            + "".join(f"{key}: {value}\r\n" for key, value in headers.items())
            + "\r\n"
        ).encode("ascii") + body
    async with asyncio.timeout(_TIMEOUT):
        writer.write(message)
        await writer.drain()


class RtspOriginGuard:
    """An async context with a credential-bearing ``url`` valid only while open.

    Protocol, connection, and TLS failures close the client connection without
    logging peer data. Context exit closes and reaps all connections and tasks.
    Instances are single-use. At most four clients and sixteen pending requests
    per client are admitted; all I/O and framing are bounded.
    """

    def __init__(self, upstream_url: str):
        try:
            upstream = urlsplit(upstream_url)
            self._origin = _origin(upstream)
            if any(ord(c) <= 32 or ord(c) >= 127 for c in upstream_url):
                raise ValueError
        except ValueError:
            raise ValueError("Invalid RTSP upstream") from None
        self._upstream = upstream
        self._username = unquote(upstream.username) if upstream.username is not None else None
        self._password = unquote(upstream.password or "")
        self._authority = upstream.netloc.rsplit("@", 1)[-1]
        self._tasks = set()
        self._server = None
        self._used = False
        self.url = None

    async def __aenter__(self):
        if self._used:
            raise RuntimeError("RTSP guard is single-use")
        self._used = True
        self._server = await asyncio.start_server(
            self._accept, "127.0.0.1", 0, limit=_MAX_HEADER, start_serving=False
        )
        port = self._server.sockets[0].getsockname()[1]
        self._local = f"127.0.0.1:{port}"
        credentials = (
            self._upstream.netloc.rsplit("@", 1)[0] + "@" if "@" in self._upstream.netloc else ""
        )
        self.url = urlunsplit(
            (
                "rtsp",
                credentials + self._local,
                self._upstream.path or "/",
                self._upstream.query,
                "",
            )
        )
        try:
            # Own the bound server before the cancellable start_serving step.
            await self._server.start_serving()
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *_):
        self.url = None
        self._server.close()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Python 3.12 waits for accepted transports too: reap them first.
        await self._server.wait_closed()

    def _accept(self, reader, writer):
        if len(self._tasks) >= _MAX_CONNECTIONS or not self._server.is_serving():
            writer.close()
            return
        task = asyncio.create_task(self._relay(reader, writer))
        self._tasks.add(task)

        def finished(done):
            # A task cancelled before its first step never runs its finally.
            writer.close()
            self._tasks.discard(done)

        task.add_done_callback(finished)

    def _target(self, value, *, upstream):
        """Translate only absolute references belonging to the expected origin."""
        parsed = urlsplit(value)
        expected = (
            self._origin
            if upstream
            else ("rtsp", ipaddress.ip_address("127.0.0.1"), int(self._local.split(":")[1]))
        )
        if _origin(parsed) != expected or parsed.username is not None:
            raise ValueError
        return urlunsplit(
            (
                "rtsp" if upstream else self._upstream.scheme,
                self._local if upstream else self._authority,
                parsed.path or "/",
                parsed.query,
                "",
            )
        )

    def _reference(self, value):
        if any(ord(c) <= 32 or ord(c) >= 127 for c in value) or "\\" in value:
            raise ValueError
        parsed = urlsplit(value)
        if parsed.scheme or parsed.netloc:
            return self._target(value, upstream=True)
        if parsed.fragment:
            raise ValueError
        return value

    async def _relay(self, reader, writer):
        remote = None
        pumps = []
        pending = {}
        channels = set()
        try:
            tls = ssl.create_default_context() if self._upstream.scheme == "rtsps" else None
            async with asyncio.timeout(_TIMEOUT):
                remote_reader, remote = await asyncio.open_connection(
                    str(self._origin[1]),
                    self._origin[2],
                    ssl=tls,
                    server_hostname=str(self._origin[1]) if tls else None,
                    limit=_MAX_HEADER,
                )

            async def requests():
                while True:
                    # Active media need not have frequent client keepalives;
                    # the upstream reader still enforces the idle deadline.
                    message = await _message(reader, allow_idle=True)
                    if isinstance(message, bytes):
                        if message[1] not in channels:
                            raise ValueError
                    else:
                        line, headers, body = message
                        method, target, version = line.split(" ")
                        if method not in _METHODS or version != "RTSP/1.0" or len(pending) >= 16:
                            raise ValueError
                        target = self._target(target, upstream=False)
                        cseq = headers["cseq"]
                        if not cseq.isdecimal() or cseq in pending:
                            raise ValueError
                        selected = _channels(headers["transport"]) if method == "SETUP" else set()
                        if "authorization" in headers:
                            headers["authorization"] = _digest(
                                headers["authorization"],
                                method,
                                target,
                                self._username,
                                self._password,
                            )
                        if "proxy-authorization" in headers or "host" in headers:
                            raise ValueError
                        pending[cseq] = method, selected
                        message = f"{method} {target} {version}", headers, body
                    await _send(remote, message)

            async def responses():
                while True:
                    message = await _message(remote_reader)
                    if isinstance(message, bytes):
                        if message[1] not in channels:
                            raise ValueError
                    else:
                        line, headers, body = message
                        version, status, _ = line.split(" ", 2)
                        if version != "RTSP/1.0" or not re.fullmatch(r"[245][0-9]{2}", status):
                            raise ValueError
                        method, selected = pending.pop(headers["cseq"])
                        if "location" in headers or "refresh" in headers:
                            raise ValueError
                        for name in ("content-base", "content-location"):
                            if name in headers:
                                headers[name] = self._reference(headers[name])
                        if "rtp-info" in headers:
                            entries = []
                            for entry in headers["rtp-info"].split(","):
                                parts = entry.strip().split(";")
                                for index, part in enumerate(parts):
                                    if part.startswith("url="):
                                        parts[index] = "url=" + self._reference(part[4:])
                                entries.append(";".join(parts))
                            headers["rtp-info"] = ",".join(entries)
                        if method == "SETUP" and status.startswith("2"):
                            if _channels(headers["transport"]) != selected:
                                raise ValueError
                            channels.update(selected)
                        if body:
                            if (
                                headers.get("content-type", "").split(";", 1)[0].lower()
                                != "application/sdp"
                            ):
                                raise ValueError
                            lines = body.decode("ascii").splitlines()
                            for index, item in enumerate(lines):
                                if item.startswith("a=control:"):
                                    lines[index] = "a=control:" + self._reference(item[10:])
                            body = ("\r\n".join(lines) + "\r\n").encode("ascii")
                        message = line, headers, body
                    await _send(writer, message)

            pumps = [asyncio.create_task(requests()), asyncio.create_task(responses())]
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        except Exception:
            # Never expose network exception messages, which can contain URLs.
            pass
        finally:
            for pump in pumps:
                pump.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
            for stream in (writer, remote):
                if stream is not None:
                    stream.close()
                    try:
                        async with asyncio.timeout(1):
                            await stream.wait_closed()
                    except (OSError, TimeoutError):
                        stream.transport.abort()
