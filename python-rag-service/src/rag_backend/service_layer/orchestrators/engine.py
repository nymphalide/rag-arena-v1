"""DBOS engine lifecycle.
"""
from dbos import DBOS, DBOSConfig


def launch_dbos(config: DBOSConfig) -> None:
    """Configure and launch the DBOS singleton.
    """
    DBOS(config=config)
    DBOS.launch()


def destroy_dbos(workflow_completion_timeout_sec: int = 30) -> None:
    """Terminate active workflows and close the DBOS singleton.
    """
    DBOS.destroy(workflow_completion_timeout_sec=workflow_completion_timeout_sec)