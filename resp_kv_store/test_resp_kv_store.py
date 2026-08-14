"""Tests for resp_kv_store, mirroring the original Rust test suite.

Uses unittest.IsolatedAsyncioTestCase (stdlib) so there is no extra test
dependency to install. Run with:
    python -m unittest test_resp_kv_store -v
"""

from __future__ import annotations

import asyncio
import unittest

from resp_kv_store import Database, handle_connection


class RespKvStoreTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        # Spin up the server on an OS-assigned port so tests don't collide
        # with each other or with a real instance on 6380.
        self.db = Database()
        self.server = await asyncio.start_server(
            lambda r, w: handle_connection(r, w, self.db), "127.0.0.1", 0
        )
        self.addr = self.server.sockets[0].getsockname()
        self._serve_task = asyncio.create_task(self.server.serve_forever())

    async def asyncTearDown(self) -> None:
        self._serve_task.cancel()
        self.server.close()
        await self.server.wait_closed()

    async def roundtrip(self, request: bytes) -> bytes:
        reader, writer = await asyncio.open_connection(*self.addr)
        writer.write(request)
        await writer.drain()
        data = await reader.read(512)
        writer.close()
        await writer.wait_closed()
        return data

    async def test_set_then_get(self) -> None:
        set_reply = await self.roundtrip(b"*3\r\n$3\r\nSET\r\n$3\r\nfoo\r\n$3\r\nbar\r\n")
        self.assertEqual(set_reply, b"+OK\r\n")

        get_reply = await self.roundtrip(b"*2\r\n$3\r\nGET\r\n$3\r\nfoo\r\n")
        self.assertEqual(get_reply, b"$3\r\nbar\r\n")

    async def test_get_missing_key_returns_null(self) -> None:
        reply = await self.roundtrip(b"*2\r\n$3\r\nGET\r\n$7\r\nmissing\r\n")
        self.assertEqual(reply, b"$-1\r\n")

    async def test_del_reports_count_removed(self) -> None:
        await self.roundtrip(b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n")
        reply = await self.roundtrip(b"*3\r\n$3\r\nDEL\r\n$1\r\nk\r\n$7\r\nmissing\r\n")
        self.assertEqual(reply, b":1\r\n")

    async def test_unknown_command_returns_error(self) -> None:
        reply = await self.roundtrip(b"*1\r\n$4\r\nNOPE\r\n")
        self.assertTrue(reply.startswith(b"-ERR unknown command"))

    async def test_ping(self) -> None:
        reply = await self.roundtrip(b"*1\r\n$4\r\nPING\r\n")
        self.assertEqual(reply, b"+PONG\r\n")


if __name__ == "__main__":
    unittest.main()
