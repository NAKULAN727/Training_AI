"""Real-time execution monitoring event bus for WebSockets and Server-Sent Events."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any, Dict, Set


class ExecutionMonitor:
    """In-process pub/sub hub streaming live orchestration events to connected clients."""

    def __init__(self) -> None:
        self._subscribers: Dict[str, Set[asyncio.Queue]] = defaultdict(set)
        self._history: Dict[str, list[Dict[str, Any]]] = defaultdict(list)

    def subscribe(self, execution_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=200)
        # Replay prior events for late-subscribing clients
        for event in self._history.get(execution_id, []):
            queue.put_nowait(event)
        self._subscribers[execution_id].add(queue)
        return queue

    def unsubscribe(self, execution_id: str, queue: asyncio.Queue) -> None:
        subs = self._subscribers.get(execution_id)
        if subs and queue in subs:
            subs.remove(queue)
        if subs is not None and not subs:
            self._subscribers.pop(execution_id, None)

    async def publish(self, execution_id: str, event: Dict[str, Any]) -> None:
        self._history[execution_id].append(event)
        for queue in list(self._subscribers.get(execution_id, ())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
