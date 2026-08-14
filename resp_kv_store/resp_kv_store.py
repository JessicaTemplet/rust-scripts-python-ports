"""A minimal Redis-compatible in-memory key-value store.

Speaks a subset of the RESP (REdis Serialization Protocol) that real
Redis clients use to send commands, so `redis-cli` can talk to this
server directly. Supports GET, SET, DEL, and PING.

State is shared across connections behind a single dict guarded by an
asyncio.Lock. Every critical section here is a plain, non-blocking dict
operation with no `await` inside it, so the lock is held only for the
duration of a synchronous dict mutation.

Run it with `python resp_kv_store.py`, then in another terminal:
    redis-cli -p 6380 SET foo bar
    redis-cli -p 6380 GET foo
    redis-cli -p 6380 DEL foo

Ported from the original Rust (tokio + bytes) implementation. Python's
asyncio event loop plays the same role tokio's runtime does: one task
per connection, cooperatively scheduled on a single thread.
"""

from __future__ import annotations

import asyncio
import logging

ADDR_HOST = "127.0.0.1"
ADDR_PORT = 6380

logger = logging.getLogger("resp_kv_store")


class ProtocolError(Exception):
    """Raised when the client sends a malformed RESP frame.

    A malformed frame can leave the byte stream desynchronized and unsafe
    to keep parsing, so the connection is closed after reporting it.
    """


class Database:
    """Shared key-value store, guarded by an asyncio.Lock."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> bytes | None:
        async with self._lock:
            return self._data.get(key)

    async def set(self, key: str, value: bytes) -> None:
        async with self._lock:
            self._data[key] = value

    async def delete(self, keys: list[str]) -> int:
        async with self._lock:
            removed = 0
            for key in keys:
                if self._data.pop(key, None) is not None:
                    removed += 1
            return removed


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    db = Database()
    server = await asyncio.start_server(
        lambda reader, writer: handle_connection(reader, writer, db),
        ADDR_HOST,
        ADDR_PORT,
    )
    logger.info("resp_kv_store listening on %s:%d", ADDR_HOST, ADDR_PORT)
    async with server:
        await server.serve_forever()


async def handle_connection(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, db: Database
) -> None:
    """Drives a single client connection until it disconnects or a fatal
    I/O error occurs.
    """
    peer = writer.get_extra_info("peername")
    try:
        while True:
            try:
                args = await read_command(reader)
            except ProtocolError as e:
                writer.write(encode_error(f"ERR {e}"))
                await writer.drain()
                return
            if args is None:
                return  # client closed the connection cleanly
            response = await execute(args, db)
            writer.write(response)
            await writer.drain()
    except (ConnectionResetError, BrokenPipeError) as e:
        logger.error("connection %s ended with error: %s", peer, e)
    finally:
        writer.close()
        with suppress_close_errors():
            await writer.wait_closed()


class suppress_close_errors:
    """Small context manager so a half-closed socket doesn't mask the
    real error that ended the connection."""

    def __enter__(self) -> "suppress_close_errors":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return exc_type in (ConnectionResetError, BrokenPipeError)


async def read_line(reader: asyncio.StreamReader) -> str | None:
    """Reads one CRLF-terminated line, trimming the trailing CRLF. Returns
    `None` only when the stream is closed before any bytes arrive, which
    distinguishes a clean disconnect from a truncated frame.
    """
    raw = await reader.readline()
    if not raw:
        return None
    return raw.rstrip(b"\r\n").decode("utf-8", errors="replace")


async def read_command(reader: asyncio.StreamReader) -> list[bytes] | None:
    """Parses one RESP request off the wire. Real Redis clients send
    commands as an array of bulk strings, e.g. `SET foo bar` becomes:
        *3\\r\\n$3\\r\\nSET\\r\\n$3\\r\\nfoo\\r\\n$3\\r\\nbar\\r\\n
    This only implements that array-of-bulk-strings form, which is all a
    client library ever sends; it does not implement the human-typed
    inline command form.
    """
    header = await read_line(reader)
    if header is None:
        return None

    if not header or header[0] != "*":
        prefix = header[0] if header else ""
        raise ProtocolError(f"expected array header starting with '*', got '{prefix}'")

    try:
        count = int(header[1:])
    except ValueError:
        raise ProtocolError("invalid array length") from None
    if count <= 0:
        return []

    args: list[bytes] = []
    for _ in range(count):
        bulk_header = await read_line(reader)
        if bulk_header is None:
            raise ProtocolError("unexpected eof reading bulk header")
        if not bulk_header or bulk_header[0] != "$":
            bprefix = bulk_header[0] if bulk_header else ""
            raise ProtocolError(f"expected bulk string starting with '$', got '{bprefix}'")
        try:
            length = int(bulk_header[1:])
        except ValueError:
            raise ProtocolError("invalid bulk length") from None

        if length < 0:
            args.append(b"")
            continue

        buf = await reader.readexactly(length)
        await reader.readexactly(2)  # trailing CRLF
        args.append(buf)

    return args


async def execute(args: list[bytes], db: Database) -> bytes:
    if not args:
        return encode_error("ERR empty command")
    cmd = args[0].decode("utf-8", errors="replace").upper()

    match cmd:
        case "PING":
            return encode_simple("PONG")

        case "GET":
            if len(args) != 2:
                return encode_error("ERR wrong number of arguments for 'get' command")
            key = args[1].decode("utf-8", errors="replace")
            value = await db.get(key)
            return encode_bulk(value) if value is not None else encode_null()

        case "SET":
            if len(args) != 3:
                return encode_error("ERR wrong number of arguments for 'set' command")
            key = args[1].decode("utf-8", errors="replace")
            await db.set(key, args[2])
            return encode_simple("OK")

        case "DEL":
            if len(args) < 2:
                return encode_error("ERR wrong number of arguments for 'del' command")
            keys = [k.decode("utf-8", errors="replace") for k in args[1:]]
            removed = await db.delete(keys)
            return encode_integer(removed)

        case other:
            return encode_error(f"ERR unknown command '{other}'")


def encode_simple(s: str) -> bytes:
    return f"+{s}\r\n".encode()


def encode_error(s: str) -> bytes:
    return f"-{s}\r\n".encode()


def encode_integer(n: int) -> bytes:
    return f":{n}\r\n".encode()


def encode_null() -> bytes:
    return b"$-1\r\n"


def encode_bulk(data: bytes) -> bytes:
    return f"${len(data)}\r\n".encode() + data + b"\r\n"


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
