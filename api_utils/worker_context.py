"""Per-worker browser context state.

Each queue worker owns an isolated browser page, stream proxy queue and
parameter/model state. ServerState exposes worker-scoped attributes through
contextvars so existing modules transparently read the current worker's state.
"""

import asyncio
from contextvars import ContextVar
from typing import Any, Dict, List, Optional


class WorkerContext:
    def __init__(
        self,
        index: int,
        stream_port: Optional[int] = None,
        proxy_settings: Optional[Dict[str, str]] = None,
    ):
        self.index = index
        self.page: Any = None
        self.is_page_ready: bool = False
        self.stream_port = stream_port
        self.stream_queue: Any = None
        self.stream_process: Any = None
        self.proxy_settings = proxy_settings
        self.storage_state_path: Optional[str] = None
        self.model_id: Optional[str] = None
        self.current_auth_profile_path: Optional[str] = None
        self.page_params_cache: Dict[str, Any] = {}
        self.params_cache_lock = asyncio.Lock()
        self.model_switching_lock = asyncio.Lock()
        self.processing_lock = asyncio.Lock()
        self.current_req_id: Optional[str] = None


_current_worker: ContextVar[Optional[WorkerContext]] = ContextVar(
    "ai_studio_proxy_worker", default=None
)

worker_contexts: List[WorkerContext] = []


def get_current_worker() -> Optional[WorkerContext]:
    return _current_worker.get()


def set_current_worker(worker: Optional[WorkerContext]):
    return _current_worker.set(worker)


def reset_current_worker(token) -> None:
    _current_worker.reset(token)
