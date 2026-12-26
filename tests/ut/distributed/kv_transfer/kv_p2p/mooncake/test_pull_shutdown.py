# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker as pw
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector

from .test_pull_worker import make_req_meta, make_thread


@pytest.fixture
def connector():
    worker = object.__new__(pw.MooncakePullConnectorWorker)
    worker._recving_thread = None
    worker._shutdown_lock = threading.Lock()
    worker.engine = object()
    facade = object.__new__(MooncakePullConnector)
    facade.connector_scheduler = None
    facade.connector_worker = worker
    return facade


@pytest.mark.parametrize("mode", ["request", "batch"])
def test_shutdown_drains_queued_and_inflight_reads(connector, mode, monkeypatch):
    monkeypatch.setattr(pw.torch.npu, "set_device", Mock())
    worker = connector.connector_worker
    receiver = make_thread(pull_transfer_mode=mode, device=0, ready_event=threading.Event(), engine=worker.engine)
    threading.Thread.__init__(receiver, daemon=True)
    receiver.executor = ThreadPoolExecutor(max_workers=1)
    worker._recving_thread = receiver
    receiver._get_remote_metadata = Mock()
    gate = threading.Event()
    stopping = threading.Event()

    def read():
        assert gate.wait(10)

    def submit(_engine, _metadata, requests, _index):
        return {receiver.executor.submit(read): (0, 0, 0, set(requests))}, None

    receiver._submit_transfer_group = submit
    for rid in ("first", "second"):
        receiver.add_requests("engine-p", {rid: make_req_meta()})
    receiver.start()
    # Observe the stop marker without depending on thread scheduling or sleeps.
    put = receiver.request_queue.put

    def put_marker(item):
        put(item)
        stopping.set()

    with patch.object(receiver.request_queue, "put", put_marker), ThreadPoolExecutor(max_workers=1) as pool:
        closing = pool.submit(connector.shutdown)
        try:
            assert stopping.wait(3)
            with pytest.raises(RuntimeError, match="shutting down"):
                receiver.add_requests("engine-p", {"late": make_req_meta()})
            with pytest.raises(RuntimeError, match="shutting down"):
                receiver.add_not_transfer_request("late-probe")
            if mode == "request":
                receiver.join(3)
                assert not receiver.is_alive()
            assert not closing.done()
            assert worker._recving_thread is receiver
        finally:
            gate.set()
        closing.result(timeout=3)
    connector.shutdown()
    assert not receiver.is_alive() and receiver.request_queue.unfinished_tasks == 0
    assert worker._recving_thread is None and receiver.engine is None
    results = receiver.get_and_clear_finished_requests()
    assert results.finished_recving == {"first", "second"} and not results.failed_recving
    with pytest.raises(RuntimeError, match="shutdown"):
        receiver.executor.submit(read)


def test_failed_drain_keeps_receiver_for_retry(connector):
    worker = connector.connector_worker
    receiver = worker._recving_thread = make_thread()
    threading.Thread.__init__(receiver, daemon=True)
    receiver.executor = Mock()
    receiver.request_queue.put(("engine-p", {"pending": make_req_meta()}))
    with pytest.raises(RuntimeError, match="did not drain"):
        connector.shutdown()
    assert worker._recving_thread is receiver
    receiver.executor.shutdown.assert_not_called()
