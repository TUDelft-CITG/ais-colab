import pytest

from ais_shader import dask_utils


class FakeCluster:
    closed = False

    def close(self):
        self.closed = True


class FakeClient:
    dashboard_link = "http://dashboard"

    def __init__(self, address=None):
        self.address = address
        self.cluster = FakeCluster()
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fake_client(monkeypatch):
    monkeypatch.setattr(dask_utils, "Client", FakeClient)


def test_closes_the_client_but_not_the_cluster_behind_a_scheduler():
    with dask_utils.get_dask_client("tcp://host:1", local_fallback=False) as client:
        assert client.address == "tcp://host:1"
        assert not client.closed
    assert client.closed
    assert not client.cluster.closed


def test_closes_the_local_cluster_it_started_also_on_errors():
    with pytest.raises(RuntimeError):
        with dask_utils.get_dask_client() as client:
            raise RuntimeError("boom")
    assert client.closed
    assert client.cluster.closed


def test_yields_no_client_without_fallback():
    with dask_utils.get_dask_client(local_fallback=False) as client:
        assert client is None


def test_rejects_an_unknown_cluster_type():
    with pytest.raises(ValueError, match="cluster_type"):
        with dask_utils.get_dask_client(cluster_type="pbs"):
            pass
