"""
Centralized server state module.

This module contains all shared state variables that were previously in server.py.
It has NO imports from project modules (only stdlib), making it safe to import
at module level anywhere in the codebase without circular dependency issues.

Worker-scoped attributes (page, stream queue, model, parameter caches, locks)
are exposed as properties that resolve to the current worker context when one
is active (see api_utils/worker_context.py), and fall back to the shared base
values otherwise.

Usage:
    from api_utils.server_state import state
    # Access state attributes
    page = state.page_instance
    state.current_ai_studio_model_id = "new-model"
"""

import asyncio
import logging
import multiprocessing
from asyncio import Event, Lock, Queue, Task
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set

def _get_current_worker():
    # Lazy import to avoid circular import during api_utils package init
    try:
        from api_utils.worker_context import get_current_worker

        return get_current_worker()
    except Exception:
        return None

if TYPE_CHECKING:
    from playwright.async_api import (
        Browser as AsyncBrowser,
    )
    from playwright.async_api import (
        Page as AsyncPage,
    )
    from playwright.async_api import (
        Playwright as AsyncPlaywright,
    )

    from api_utils.context_types import QueueItem
    from models.logging import WebSocketConnectionManager


class ServerState:
    """
    Centralized container for all server state.

    This class holds all mutable state that needs to be shared across modules.
    Using a class allows for better organization and easier testing (state can be reset).
    """

    def __init__(self) -> None:
        """Initialize all state variables with default values."""
        self.reset()

    def reset(self) -> None:
        """Reset all state to initial values. Useful for testing."""
        # --- Stream Queue ---
        self._STREAM_QUEUE: Optional[multiprocessing.Queue] = None
        self._STREAM_PROCESS: Optional[multiprocessing.Process] = None

        # --- Playwright/Browser State ---
        self.playwright_manager: Optional["AsyncPlaywright"] = None
        self.browser_instance: Optional["AsyncBrowser"] = None
        self._page_instance: Optional["AsyncPage"] = None
        self.is_playwright_ready: bool = False
        self.is_browser_connected: bool = False
        self.is_page_ready: bool = False
        self.is_initializing: bool = False

        # --- Proxy Configuration ---
        self._PLAYWRIGHT_PROXY_SETTINGS: Optional[Dict[str, str]] = None

        # --- Model State ---
        self.global_model_list_raw_json: Optional[str] = None
        self.parsed_model_list: List[Dict[str, Any]] = []
        self.model_list_fetch_event: Event = asyncio.Event()
        self._current_ai_studio_model_id: Optional[str] = None
        self._current_auth_profile_path: Optional[str] = None
        self._model_switching_lock: Lock = Lock()
        self.excluded_model_ids: Set[str] = set()

        # --- Request Processing State ---
        self.request_queue: "Optional[Queue[QueueItem]]" = None
        self._processing_lock: Optional[Lock] = None
        self.worker_task: "Optional[Task[None]]" = None

        # --- Parameter Cache ---
        self._page_params_cache: Dict[str, Any] = {}
        self._params_cache_lock: Lock = Lock()

        # --- Debug Logging State ---
        self.console_logs: List[Dict[str, Any]] = []
        self.network_log: Dict[str, List[Dict[str, Any]]] = {
            "requests": [],
            "responses": [],
        }

        # --- Logging ---
        self.logger: logging.Logger = logging.getLogger("AIStudioProxyServer")
        self.log_ws_manager: Optional["WebSocketConnectionManager"] = None

        # --- Control Flags ---
        self.should_exit: bool = False
        self.quota_watchdog: Optional[Callable] = None

    # --- Worker-scoped properties ---

    @property
    def page_instance(self):
        w = _get_current_worker()
        return w.page if w is not None else self._page_instance

    @page_instance.setter
    def page_instance(self, value):
        w = _get_current_worker()
        if w is not None:
            w.page = value
        else:
            self._page_instance = value

    @property
    def current_ai_studio_model_id(self):
        w = _get_current_worker()
        return w.model_id if w is not None else self._current_ai_studio_model_id

    @current_ai_studio_model_id.setter
    def current_ai_studio_model_id(self, value):
        w = _get_current_worker()
        if w is not None:
            w.model_id = value
        else:
            self._current_ai_studio_model_id = value

    @property
    def current_auth_profile_path(self):
        w = _get_current_worker()
        return (
            w.current_auth_profile_path
            if w is not None
            else self._current_auth_profile_path
        )

    @current_auth_profile_path.setter
    def current_auth_profile_path(self, value):
        w = _get_current_worker()
        if w is not None:
            w.current_auth_profile_path = value
        else:
            self._current_auth_profile_path = value

    @property
    def STREAM_QUEUE(self):
        w = _get_current_worker()
        return w.stream_queue if w is not None else self._STREAM_QUEUE

    @STREAM_QUEUE.setter
    def STREAM_QUEUE(self, value):
        w = _get_current_worker()
        if w is not None:
            w.stream_queue = value
        else:
            self._STREAM_QUEUE = value

    @property
    def STREAM_PROCESS(self):
        w = _get_current_worker()
        return w.stream_process if w is not None else self._STREAM_PROCESS

    @STREAM_PROCESS.setter
    def STREAM_PROCESS(self, value):
        w = _get_current_worker()
        if w is not None:
            w.stream_process = value
        else:
            self._STREAM_PROCESS = value

    @property
    def page_params_cache(self):
        w = _get_current_worker()
        return w.page_params_cache if w is not None else self._page_params_cache

    @page_params_cache.setter
    def page_params_cache(self, value):
        w = _get_current_worker()
        if w is not None:
            w.page_params_cache = value
        else:
            self._page_params_cache = value

    @property
    def params_cache_lock(self):
        w = _get_current_worker()
        return w.params_cache_lock if w is not None else self._params_cache_lock

    @params_cache_lock.setter
    def params_cache_lock(self, value):
        w = _get_current_worker()
        if w is not None:
            w.params_cache_lock = value
        else:
            self._params_cache_lock = value

    @property
    def model_switching_lock(self):
        w = _get_current_worker()
        return w.model_switching_lock if w is not None else self._model_switching_lock

    @model_switching_lock.setter
    def model_switching_lock(self, value):
        w = _get_current_worker()
        if w is not None:
            w.model_switching_lock = value
        else:
            self._model_switching_lock = value

    @property
    def processing_lock(self):
        w = _get_current_worker()
        return w.processing_lock if w is not None else self._processing_lock

    @processing_lock.setter
    def processing_lock(self, value):
        w = _get_current_worker()
        if w is not None:
            w.processing_lock = value
        else:
            self._processing_lock = value

    @property
    def PLAYWRIGHT_PROXY_SETTINGS(self):
        w = _get_current_worker()
        return w.proxy_settings if w is not None else self._PLAYWRIGHT_PROXY_SETTINGS

    @PLAYWRIGHT_PROXY_SETTINGS.setter
    def PLAYWRIGHT_PROXY_SETTINGS(self, value):
        w = _get_current_worker()
        if w is not None:
            w.proxy_settings = value
        else:
            self._PLAYWRIGHT_PROXY_SETTINGS = value

    # Deleters allow mock.patch.object(state, "attr", value) to restore defaults

    @page_instance.deleter
    def page_instance(self):
        w = _get_current_worker()
        if w is not None:
            w.page = None
        else:
            self._page_instance = None

    @current_ai_studio_model_id.deleter
    def current_ai_studio_model_id(self):
        w = _get_current_worker()
        if w is not None:
            w.model_id = None
        else:
            self._current_ai_studio_model_id = None

    @current_auth_profile_path.deleter
    def current_auth_profile_path(self):
        w = _get_current_worker()
        if w is not None:
            w.current_auth_profile_path = None
        else:
            self._current_auth_profile_path = None

    @STREAM_QUEUE.deleter
    def STREAM_QUEUE(self):
        w = _get_current_worker()
        if w is not None:
            w.stream_queue = None
        else:
            self._STREAM_QUEUE = None

    @STREAM_PROCESS.deleter
    def STREAM_PROCESS(self):
        w = _get_current_worker()
        if w is not None:
            w.stream_process = None
        else:
            self._STREAM_PROCESS = None

    @page_params_cache.deleter
    def page_params_cache(self):
        w = _get_current_worker()
        if w is not None:
            w.page_params_cache = {}
        else:
            self._page_params_cache = {}

    @params_cache_lock.deleter
    def params_cache_lock(self):
        w = _get_current_worker()
        if w is not None:
            w.params_cache_lock = Lock()
        else:
            self._params_cache_lock = Lock()

    @model_switching_lock.deleter
    def model_switching_lock(self):
        w = _get_current_worker()
        if w is not None:
            w.model_switching_lock = Lock()
        else:
            self._model_switching_lock = Lock()

    @processing_lock.deleter
    def processing_lock(self):
        w = _get_current_worker()
        if w is not None:
            w.processing_lock = Lock()
        else:
            self._processing_lock = None

    @PLAYWRIGHT_PROXY_SETTINGS.deleter
    def PLAYWRIGHT_PROXY_SETTINGS(self):
        w = _get_current_worker()
        if w is not None:
            w.proxy_settings = None
        else:
            self._PLAYWRIGHT_PROXY_SETTINGS = None

    def clear_debug_logs(self) -> None:
        """Clear console and network logs (called after each request)."""
        self.console_logs = []
        self.network_log = {"requests": [], "responses": []}


# Global singleton instance
state = ServerState()


# Convenience exports for backward compatibility
# These allow direct attribute access like: from server_state import page_instance
# But the recommended way is: from api_utils.server_state import state; state.page_instance


def __getattr__(name: str) -> Any:
    """
    Module-level attribute access for backward compatibility.

    Allows:
        from server_state import page_instance
    Instead of:
        from api_utils.server_state import state
        page_instance = state.page_instance
    """
    if hasattr(state, name):
        return getattr(state, name)
    raise AttributeError(f"module 'server_state' has no attribute '{name}'")
