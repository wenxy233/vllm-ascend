# SPDX-License-Identifier: Apache-2.0
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker as pw
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector


def worker():
    w = object.__new__(pw.MooncakePullConnectorWorker)
    w.engine = object()
    w._recving_thread = None
    return w


@pytest.mark.parametrize("mode", ["request", "batch"])
def test_receive_queue_drained_before_unregister(mode):
    w = worker()
    q = object.__new__(pw.MooncakePullRecvingThread)
    threading.Thread.__init__(q, daemon=True)
    q.device = 0
    q.engine = w.engine
    q.ready_event = threading.Event()
    q.executor = ThreadPoolExecutor(max_workers=1)
    q.request_queue = queue.Queue()
    q._process_next = getattr(q, "_process_next_" + mode)
    w._recving_thread = q
    gate = threading.Event()
    completed = threading.Event()
    events = []

    def pending_read():
        assert gate.wait(5)
        events.append("read")
        completed.set()

    def unregister():
        assert completed.is_set() and not q.is_alive()
        events.append("unregister")

    with patch.object(pw.torch.npu, "set_device"), patch.object(pw, "global_te") as transfer_engine:
        transfer_engine.transfer_engine = w.engine
        transfer_engine.registered_buffers = [(32, 128)]
        transfer_engine.unregister_buffer.side_effect = unregister
        transfer_engine.release_engine_and_registrations.side_effect = lambda: events.append("release") or [(32, 128)]
        q.start()
        assert q.ready_event.wait(3)
        future = q.executor.submit(pending_read)
        with ThreadPoolExecutor(max_workers=1) as pool:
            shutdown = pool.submit(w.close_dedicated_transfer_engine)
            q.join(3)
            assert not q.is_alive()
            assert not shutdown.done()
            transfer_engine.unregister_buffer.assert_not_called()
            gate.set()
            future.result(timeout=3)
            shutdown.result(timeout=3)
        w.close_dedicated_transfer_engine()
        assert events == ["read", "unregister", "release"]
        assert w.engine is None and q.engine is None and w._recving_thread is None


def test_other_engine_rejected():
    w = worker()
    with patch.object(pw, "global_te") as transfer_engine, pytest.raises(RuntimeError, match="dedicated registered"):
        w.close_dedicated_transfer_engine()
    transfer_engine.unregister_buffer.assert_not_called()
    transfer_engine.release_engine_and_registrations.assert_not_called()


def test_unregister_failure_keeps_engine():
    w = worker()
    with patch.object(pw, "global_te") as transfer_engine:
        transfer_engine.transfer_engine = w.engine
        transfer_engine.registered_buffers = [(32, 128)]
        transfer_engine.unregister_buffer.side_effect = RuntimeError("still registered")
        with pytest.raises(RuntimeError, match="still registered"):
            w.close_dedicated_transfer_engine()
        assert w.engine is transfer_engine.transfer_engine
        transfer_engine.release_engine_and_registrations.assert_not_called()


def test_default_unchanged():
    c = object.__new__(MooncakePullConnector)
    c.connector_worker = worker()
    c.connector_scheduler = None
    c.kv_transfer_config = Mock()
    c.kv_transfer_config.get_from_extra_config.return_value = False
    with patch.object(pw, "global_te") as transfer_engine:
        c.shutdown()
    transfer_engine.unregister_buffer.assert_not_called()
    transfer_engine.release_engine_and_registrations.assert_not_called()
