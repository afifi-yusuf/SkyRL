"""CPU tests for the libfabric version warning in ``rdt_libfabric_shim`` (SkyRL issue 2850).

uv run --isolated --extra dev --extra skyrl-train pytest tests/backends/skyrl_train/weight_sync/test_rdt_libfabric_shim.py
"""

import logging

import pytest

from skyrl.backends.skyrl_train.weight_sync.sharded_rdt import (
    rdt_libfabric_shim as shim,
)


@pytest.mark.parametrize(
    "version,fixed",
    [
        ("2.1.0amzn3.0", False),  # aws-efa-installer 1.42.0
        ("2.4.0amzn1.0", False),  # 1.47.0
        ("2.4.0amzn5.0", False),  # 1.49.0
        ("2.6.0", False),  # upstream 2.6.0 does not have the change
        ("2.6.0amzn1.0", True),  # 1.50.0, the first release with it
        ("2.7.0", True),
        ("2.7.0amzn4.0", True),  # 1.52.0
        ("2.8.0rc1", True),
        ("3.0.0", True),
        ("1.22.0amzn4.0", False),
        ("not a version", False),
    ],
)
def test_libfabric_has_async_cuda_ipc_copy(version, fixed):
    assert shim.libfabric_has_async_cuda_ipc_copy(version) is fixed


@pytest.fixture
def old_libfabric_on_efa(monkeypatch):
    """An EFA node with an affected libfabric, no workaround set, and no warning logged yet."""
    monkeypatch.setattr(shim, "_efa_present", lambda: True)
    monkeypatch.setattr(shim, "libfabric_version", lambda: "2.4.0amzn1.0")
    monkeypatch.setattr(shim, "_warned_libfabric", False)
    monkeypatch.delenv("FI_EFA_ENABLE_SHM_TRANSFER", raising=False)


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "libfabric" in r.getMessage()]


def test_an_old_libfabric_on_efa_warns_one_time(old_libfabric_on_efa, caplog):
    with caplog.at_level(logging.WARNING, logger=shim.logger.name):
        shim.warn_if_libfabric_completes_reads_early()
        shim.warn_if_libfabric_completes_reads_early()
    (message,) = _warnings(caplog)
    assert "2.4.0amzn1.0" in message and "FI_EFA_ENABLE_SHM_TRANSFER=0" in message and "1.50.0" in message


@pytest.mark.parametrize(
    "case",
    ["fixed libfabric", "no EFA device", "shm transfer off", "version not readable"],
)
def test_no_warning_when_the_node_is_not_affected(old_libfabric_on_efa, monkeypatch, caplog, case):
    if case == "fixed libfabric":
        monkeypatch.setattr(shim, "libfabric_version", lambda: "2.7.0amzn4.0")
    elif case == "no EFA device":
        monkeypatch.setattr(shim, "_efa_present", lambda: False)
    elif case == "shm transfer off":
        monkeypatch.setenv("FI_EFA_ENABLE_SHM_TRANSFER", "0")
    else:
        monkeypatch.setattr(shim, "libfabric_version", lambda: None)
    with caplog.at_level(logging.WARNING, logger=shim.logger.name):
        shim.warn_if_libfabric_completes_reads_early()
    assert _warnings(caplog) == []


def test_shm_transfer_left_on_still_warns(old_libfabric_on_efa, monkeypatch, caplog):
    monkeypatch.setenv("FI_EFA_ENABLE_SHM_TRANSFER", "1")
    with caplog.at_level(logging.WARNING, logger=shim.logger.name):
        shim.warn_if_libfabric_completes_reads_early()
    assert len(_warnings(caplog)) == 1


def test_libfabric_version_is_none_without_the_library(monkeypatch):
    def missing(name):
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(shim.ctypes, "CDLL", missing)
    assert shim.libfabric_version() is None
