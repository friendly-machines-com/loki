"""Shared subprocess stream framing, buffering, and flow control."""

import asyncio
import os
import unittest
from unittest import mock

from loki_agent import streams


class ProcessProtocolTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.name == 'posix', 'POSIX pipe readiness')
    async def test_guardian_exit_drains_existing_bytes_without_waiting_for_writer_eof(self):
        read_fd, writer = os.pipe()
        self.addCleanup(os.close, writer)
        with os.fdopen(read_fd, 'rb', buffering=0) as source:
            pipe = mock.Mock()
            pipe.get_extra_info.return_value = source
            pipe.is_closing.return_value = False
            transport = mock.Mock()
            transport.get_pipe_transport.side_effect = lambda fd: pipe if fd == 1 else None
            protocol = streams.ProcessProtocol(finish_stdout_on_exit=True)
            pipe.close.side_effect = lambda: protocol.pipe_connection_lost(1, None)
            protocol.connection_made(transport)
            os.write(writer, b'last record\npartial')

            # Feed the transport's notification only after the exit callback.
            # Our borrowed writer remains open past both final reads.
            protocol.process_exited()
            pipe.close.assert_not_called()
            protocol.pipe_data_received(1, source.read(64))
            self.assertEqual(await protocol.stdout.readline(), b'last record\n')
            pipe.close.assert_called_once()
            self.assertEqual(await protocol.stdout.readline(), b'partial')
            self.assertEqual(await protocol.stdout.readline(), b'')

    async def test_shared_protocol_framing_retains_backpressure_limits_and_eof_tail(self):
        stdout, stderr = mock.Mock(), mock.Mock()
        stdout.is_closing.return_value = stderr.is_closing.return_value = False
        transport = mock.Mock()
        transport.get_pipe_transport.side_effect = lambda fd: {0: None, 1: stdout, 2: stderr}[fd]
        protocol = streams.ProcessProtocol(limit=3)
        protocol.connection_made(transport)
        pending = asyncio.create_task(protocol.stdout.readline())
        try:
            await asyncio.sleep(0)
            protocol.pipe_data_received(1, b'abc\nZ')
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            stdout.pause_reading.assert_called_once_with()
            stdout.resume_reading.assert_not_called()
            self.assertEqual(await protocol.stdout.readline(), b'abc\n')
            stdout.resume_reading.assert_called_once_with()
            protocol.pipe_connection_lost(1, None)
            self.assertEqual(await protocol.stdout.readline(), b'Z')
            protocol.pipe_data_received(2, b'abcd\n')
            with self.assertRaisesRegex(ValueError, 'size limit'):
                await protocol.stderr.readline()
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            protocol.connection_lost(None)
