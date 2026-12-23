"""Shared Dask client/cluster helpers for ais-shader."""

import logging
import os
from contextlib import contextmanager
from typing import Iterator, Optional

from dask.distributed import Client

logger = logging.getLogger(__name__)


@contextmanager
def get_dask_client(
    scheduler: Optional[str] = None,
    local_fallback: bool = True,
    cluster_type: str = "local",
    n_workers: int = 4,
    cores_per_worker: int = 16,
    memory_per_worker: str = "28GB",
    walltime: str = "01:00:00",
    queue: str = "rome",
    interface: str = "ib0",
) -> Iterator[Optional[Client]]:
    """Yield a client for a Dask scheduler, a Slurm cluster or a local cluster.

    On exit the client is closed, together with any cluster started here; a
    cluster behind ``scheduler`` keeps running. With ``local_fallback=False``
    and no scheduler or Slurm cluster requested, yield None so that optional
    Dask pipelines run in-process.
    """
    if scheduler:
        logger.info("Connecting to Dask scheduler at %s...", scheduler)
        client = Client(scheduler)
    elif cluster_type == "slurm":
        try:
            from dask_jobqueue import SLURMCluster
        except ImportError as exc:
            raise ImportError(
                "dask-jobqueue is required for cluster_type='slurm'. "
                "Install it with `pip install ais-shader[slurm]` or `uv sync --extra slurm`."
            ) from exc

        os.makedirs("logs/dask_slurm", exist_ok=True)
        logger.info(
            "Launching SLURMCluster (queue=%s, workers=%d, cores=%d, mem=%s, walltime=%s)...",
            queue, n_workers, cores_per_worker, memory_per_worker, walltime,
        )
        cluster = SLURMCluster(
            queue=queue,
            cores=cores_per_worker,
            memory=memory_per_worker,
            walltime=walltime,
            interface=interface,
            log_directory="logs/dask_slurm",
            job_extra_directives=[
                "--output=logs/dask_slurm/dask_worker_%j.out",
                "--error=logs/dask_slurm/dask_worker_%j.err",
            ],
        )
        cluster.scale(jobs=n_workers)
        client = Client(cluster)
        logger.info("Waiting for at least 1 Slurm worker to register...")
        client.wait_for_workers(1, timeout=180)
        logger.info("Connected Slurm workers: %d", len(client.scheduler_info()["workers"]))
    elif cluster_type != "local":
        raise ValueError(f"Unsupported cluster_type: {cluster_type!r}. Expected 'local' or 'slurm'.")
    elif local_fallback:
        logger.info("Starting Local Dask Client...")
        client = Client()
    else:
        yield None
        return

    logger.info("Dask dashboard: %s", client.dashboard_link)
    cluster = None if scheduler else client.cluster
    try:
        yield client
    finally:
        client.close()
        if cluster is not None:
            cluster.close()
