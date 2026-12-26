# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker as pw
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE

from .test_pull_worker import make_req_meta, make_thread


@pytest.fixture
def engine(monkeypatch):
    manager = GlobalTE()
    monkeypatch.setattr(pw, "global_te", manager)
    return manager


def make_worker(extra, cls=pw.MooncakePullConnectorWorker):
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(get_from_extra_config=extra.get))
    with patch.object(pw.MooncakeBaseConnectorWorker, "__init__", return_value=None):
        return cls(config, "engine", Mock())


@pytest.fixture
def connector(engine, request):
    worker = make_worker(getattr(request, "param", {}))
    worker.engine = engine.transfer_engine = Mock()
    worker.engine.register_memory.return_value = 0
    worker.engine.unregister_memory.return_value = 0
    engine.register_buffer([32, 64], [16, 16])
    facade = object.__new__(MooncakePullConnector)
    facade.connector_scheduler = None
    facade.connector_worker = worker
    return facade


@pytest.mark.parametrize("mode", ["request", "batch"])
@pytest.mark.parametrize(
    "connector,dedicated", [({}, False), ({"close_dedicated_pull_engine": True}, True)], indirect=["connector"]
)
def test_shutdown_drains_queued_and_inflight_reads(connector, engine, mode, dedicated, monkeypatch):
    monkeypatch.setattr(pw.torch.npu, "set_device", Mock())
    worker = connector.connector_worker
    native = worker.engine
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
            native.unregister_memory.assert_not_called()
        finally:
            gate.set()
        closing.result(timeout=3)
    connector.shutdown()
    assert not receiver.is_alive() and receiver.request_queue.unfinished_tasks == 0
    assert worker._recving_thread is None and receiver.engine is None
    results = receiver.get_and_clear_finished_requests()
    assert results.finished_recving == {"first", "second"} and not results.failed_recving
    if dedicated:
        assert native.unregister_memory.call_args_list == [call(32), call(64)]
        assert engine.transfer_engine is None and worker.engine is None
        assert not engine.registered_buffers
    else:
        native.unregister_memory.assert_not_called()
        assert engine.transfer_engine is native and engine.registered_buffers == [(32, 16), (64, 16)]
    with pytest.raises(RuntimeError, match="shutdown"):
        receiver.executor.submit(read)


@pytest.mark.parametrize("connector", [{"close_dedicated_pull_engine": True}], indirect=True)
def test_failed_drain_keeps_receiver_for_retry(connector, engine):
    worker = connector.connector_worker
    receiver = worker._recving_thread = make_thread()
    threading.Thread.__init__(receiver, daemon=True)
    receiver.executor = Mock()
    receiver.request_queue.put(("engine-p", {"pending": make_req_meta()}))
    with pytest.raises(RuntimeError, match="did not drain"):
        connector.shutdown()
    assert worker._recving_thread is receiver
    receiver.executor.shutdown.assert_not_called()
    assert worker.engine is engine.transfer_engine
    worker.engine.unregister_memory.assert_not_called()


@pytest.mark.parametrize("connector", [{"close_dedicated_pull_engine": True}], indirect=True)
def test_idle_receiver_can_retry_executor_shutdown(connector, engine, monkeypatch):
    monkeypatch.setattr(pw.torch.npu, "set_device", Mock())
    worker = connector.connector_worker
    receiver = worker._recving_thread = make_thread(device=0, ready_event=threading.Event(), engine=worker.engine)
    threading.Thread.__init__(receiver, daemon=True)
    receiver.executor = Mock()
    receiver.executor.shutdown.side_effect = [RuntimeError("executor busy"), None]
    receiver.start()
    with pytest.raises(RuntimeError, match="executor busy"):
        connector.shutdown()
    assert not receiver.is_alive() and worker._recving_thread is receiver
    assert receiver.engine is engine.transfer_engine
    worker.engine.unregister_memory.assert_not_called()
    connector.shutdown()
    assert receiver.request_queue.unfinished_tasks == 0
    assert worker._recving_thread is None and engine.transfer_engine is None


@pytest.mark.parametrize("connector", [{"close_dedicated_pull_engine": True}], indirect=True)
def test_producer_retries_only_failed_registrations(connector, engine):
    worker = connector.connector_worker
    native = worker.engine
    native.unregister_memory.side_effect = [0, 1, 0]
    with pytest.raises(RuntimeError, match="unregistration failed"):
        connector.shutdown()
    assert worker.engine is engine.transfer_engine is native
    connector.shutdown()
    connector.shutdown()
    assert native.unregister_memory.call_args_list == [call(32), call(64), call(64)]
    assert worker.engine is None and engine.transfer_engine is None


def test_dedicated_shutdown_rejects_unsafe_configuration(engine):
    with pytest.raises(ValueError, match="boolean"):
        make_worker({"close_dedicated_pull_engine": "false"})
    dedicated = {"close_dedicated_pull_engine": True}
    with pytest.raises(ValueError, match="standard Mooncake"):
        make_worker(dedicated, pw._MemFabricPullWorker)
    engine.transfer_engine = Mock()
    with pytest.raises(ValueError, match="pre-existing"):
        make_worker(dedicated)


@pytest.mark.parametrize("connector", [{"close_dedicated_pull_engine": True}], indirect=True)
def test_replacement_engine_is_never_released(connector, engine):
    replacement = engine.transfer_engine = Mock()
    with pytest.raises(RuntimeError, match="dedicated registered"):
        connector.shutdown()
    replacement.unregister_memory.assert_not_called()
    assert engine.transfer_engine is replacement
