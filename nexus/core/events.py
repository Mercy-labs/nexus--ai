"""
NEXUS Core Event System.

Provides an asynchronous, in-process event bus supporting:
- Typed event envelopes.
- Multiple subscribers per event type.
- Concurrent event delivery.
- Subscription management.
- Event correlation and causation.
- Handler timeouts.
- Bounded event history.
- Failure isolation between handlers.
- Event filtering.
- Graceful shutdown.

This is the local event transport. Distributed event delivery,
durable queues and cross-process messaging will be implemented
as separate infrastructure adapters.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import (
    Any,
    Awaitable,
    Callable,
    Generic,
    TypeVar,
)
from uuid import uuid4


logger = logging.getLogger("nexus.events")

T = TypeVar("T")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------
# Event classifications
# ---------------------------------------------------------------------

class EventCategory(str, Enum):
    SYSTEM = "system"
    TASK = "task"
    AGENT = "agent"
    MODEL = "model"
    MEMORY = "memory"
    INTERNET = "internet"
    EXECUTION = "execution"
    RESEARCH = "research"
    TRAINING = "training"
    VERIFICATION = "verification"
    SECURITY = "security"
    EXPERIMENT = "experiment"
    EVOLUTION = "evolution"


class EventPriority(int, Enum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


class EventDeliveryStatus(str, Enum):
    PUBLISHED = "published"
    DELIVERED = "delivered"
    PARTIALLY_DELIVERED = "partially_delivered"
    FAILED = "failed"


# ---------------------------------------------------------------------
# Event envelope
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class EventEnvelope(Generic[T]):
    """
    Standard event wrapper.

    Event payloads should contain serialisable information and
    should never contain raw credentials or secret material.
    """

    event_type: str
    category: EventCategory
    payload: T

    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=utc_now)

    source: str = "unknown"
    correlation_id: str | None = None
    causation_id: str | None = None

    priority: EventPriority = EventPriority.NORMAL
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "category": self.category.value,
            "payload": self.payload,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
            "correlation_id": self.correlation_id,
            "causation_id": self.causation_id,
            "priority": self.priority.value,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------
# Event delivery result
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class HandlerResult:
    handler_name: str
    successful: bool
    duration_seconds: float
    error: str | None = None


@dataclass(frozen=True, slots=True)
class EventDeliveryReport:
    event_id: str
    status: EventDeliveryStatus
    handlers_attempted: int
    handlers_succeeded: int
    handlers_failed: int
    results: tuple[HandlerResult, ...]
    completed_at: datetime = field(default_factory=utc_now)


# ---------------------------------------------------------------------
# Subscription definitions
# ---------------------------------------------------------------------

EventHandler = Callable[
    [EventEnvelope[Any]],
    Awaitable[None] | None,
]


@dataclass(slots=True)
class EventSubscription:
    subscription_id: str
    event_type: str
    handler: EventHandler
    name: str
    priority: int = 0
    active: bool = True
    once: bool = False


# ---------------------------------------------------------------------
# Event bus
# ---------------------------------------------------------------------

class EventBus:
    """
    Asynchronous in-process event dispatcher.

    A handler failure does not prevent other subscribers from
    receiving the same event.
    """

    def __init__(
        self,
        *,
        handler_timeout_seconds: float = 30.0,
        history_limit: int = 1000,
        max_concurrent_handlers: int = 32,
    ) -> None:
        if handler_timeout_seconds <= 0:
            raise ValueError(
                "handler_timeout_seconds must be positive"
            )

        if history_limit < 0:
            raise ValueError("history_limit cannot be negative")

        if max_concurrent_handlers < 1:
            raise ValueError(
                "max_concurrent_handlers must be at least 1"
            )

        self._subscriptions: dict[
            str,
            list[EventSubscription],
        ] = {}

        self._history: deque[EventEnvelope[Any]] = deque(
            maxlen=history_limit or None
        )

        self._history_enabled = history_limit > 0

        self._handler_timeout = handler_timeout_seconds

        self._semaphore = asyncio.Semaphore(
            max_concurrent_handlers
        )

        self._lock = asyncio.Lock()
        self._closed = False

        self._published_count = 0
        self._delivered_count = 0
        self._failed_count = 0

    # -----------------------------------------------------------------
    # Subscription management
    # -----------------------------------------------------------------

    async def subscribe(
        self,
        event_type: str,
        handler: EventHandler,
        *,
        name: str | None = None,
        priority: int = 0,
        once: bool = False,
    ) -> str:
        """Register a handler for an event type."""

        if self._closed:
            raise RuntimeError("Event bus is closed")

        if not event_type.strip():
            raise ValueError("event_type cannot be empty")

        if not callable(handler):
            raise TypeError("handler must be callable")

        subscription = EventSubscription(
            subscription_id=str(uuid4()),
            event_type=event_type,
            handler=handler,
            name=name or getattr(
                handler,
                "__name__",
                "anonymous-handler",
            ),
            priority=priority,
            once=once,
        )

        async with self._lock:
            self._subscriptions.setdefault(
                event_type,
                [],
            ).append(subscription)

            self._subscriptions[event_type].sort(
                key=lambda item: item.priority,
                reverse=True,
            )

        return subscription.subscription_id

    async def unsubscribe(
        self,
        subscription_id: str,
    ) -> bool:
        """Remove a subscription by its identifier."""

        async with self._lock:
            for event_type, subscriptions in list(
                self._subscriptions.items()
            ):
                remaining = [
                    item
                    for item in subscriptions
                    if item.subscription_id != subscription_id
                ]

                if len(remaining) != len(subscriptions):
                    self._subscriptions[event_type] = remaining

                    if not remaining:
                        del self._subscriptions[event_type]

                    return True

        return False

    async def unsubscribe_all(
        self,
        event_type: str | None = None,
    ) -> int:
        """Remove subscriptions and return the number removed."""

        async with self._lock:
            if event_type is not None:
                removed = len(
                    self._subscriptions.pop(event_type, [])
                )
                return removed

            removed = sum(
                len(items)
                for items in self._subscriptions.values()
            )

            self._subscriptions.clear()

            return removed

    # -----------------------------------------------------------------
    # Event publication
    # -----------------------------------------------------------------

    async def publish(
        self,
        event: EventEnvelope[Any],
    ) -> EventDeliveryReport:
        """
        Publish an event to all active matching subscribers.

        Delivery is concurrent and isolated: each subscriber is
        independently monitored for failure or timeout.
        """

        if self._closed:
            raise RuntimeError("Cannot publish to a closed event bus")

        async with self._lock:
            subscribers = [
                subscription
                for subscription in self._subscriptions.get(
                    event.event_type,
                    [],
                )
                if subscription.active
            ]

            if self._history_enabled:
                self._history.append(event)

            self._published_count += 1

        if not subscribers:
            return EventDeliveryReport(
                event_id=event.event_id,
                status=EventDeliveryStatus.PUBLISHED,
                handlers_attempted=0,
                handlers_succeeded=0,
                handlers_failed=0,
                results=(),
            )

        tasks = [
            self._deliver_to_handler(
                subscription,
                event,
            )
            for subscription in subscribers
        ]

        results = await asyncio.gather(*tasks)

        succeeded = sum(
            result.successful
            for result in results
        )

        failed = len(results) - succeeded

        async with self._lock:
            self._delivered_count += succeeded
            self._failed_count += failed

            for subscription in subscribers:
                if subscription.once:
                    current = self._subscriptions.get(
                        subscription.event_type,
                        [],
                    )

                    self._subscriptions[
                        subscription.event_type
                    ] = [
                        item
                        for item in current
                        if item.subscription_id
                        != subscription.subscription_id
                    ]

        if failed == 0:
            status = EventDeliveryStatus.DELIVERED
        elif succeeded > 0:
            status = EventDeliveryStatus.PARTIALLY_DELIVERED
        else:
            status = EventDeliveryStatus.FAILED

        return EventDeliveryReport(
            event_id=event.event_id,
            status=status,
            handlers_attempted=len(results),
            handlers_succeeded=succeeded,
            handlers_failed=failed,
            results=tuple(results),
        )

    async def _deliver_to_handler(
        self,
        subscription: EventSubscription,
        event: EventEnvelope[Any],
    ) -> HandlerResult:
        """Execute one subscriber with timeout and isolation."""

        loop = asyncio.get_running_loop()
        started = loop.time()

        try:
            async with self._semaphore:
                result = subscription.handler(event)

                if inspect.isawaitable(result):
                    await asyncio.wait_for(
                        result,
                        timeout=self._handler_timeout,
                    )

            return HandlerResult(
                handler_name=subscription.name,
                successful=True,
                duration_seconds=loop.time() - started,
            )

        except asyncio.CancelledError:
            raise

        except Exception as error:
            logger.exception(
                "Event handler failed: %s",
                subscription.name,
            )

            return HandlerResult(
                handler_name=subscription.name,
                successful=False,
                duration_seconds=loop.time() - started,
                error=f"{type(error).__name__}: {error}",
            )

    # -----------------------------------------------------------------
    # History and diagnostics
    # -----------------------------------------------------------------

    async def get_history(
        self,
        *,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[EventEnvelope[Any]]:
        if limit < 1:
            raise ValueError("limit must be at least 1")

        async with self._lock:
            events = list(self._history)

        if event_type is not None:
            events = [
                event
                for event in events
                if event.event_type == event_type
            ]

        return events[-limit:]

    async def get_subscriptions(
        self,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        async with self._lock:
            subscriptions = [
                item
                for group in self._subscriptions.values()
                for item in group
            ]

        if event_type is not None:
            subscriptions = [
                item
                for item in subscriptions
                if item.event_type == event_type
            ]

        return [
            {
                "subscription_id": item.subscription_id,
                "event_type": item.event_type,
                "name": item.name,
                "priority": item.priority,
                "active": item.active,
                "once": item.once,
            }
            for item in subscriptions
        ]

    async def statistics(self) -> dict[str, int | bool]:
        async with self._lock:
            return {
                "published": self._published_count,
                "delivered": self._delivered_count,
                "failed": self._failed_count,
                "subscriptions": sum(
                    len(items)
                    for items in self._subscriptions.values()
                ),
                "event_types": len(self._subscriptions),
                "history_size": len(self._history),
                "closed": self._closed,
            }

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    async def close(self) -> None:
        """
        Close the bus and remove subscriptions.

        The bus does not own or cancel external background tasks.
        """

        async with self._lock:
            self._closed = True
            self._subscriptions.clear()


# ---------------------------------------------------------------------
# Global event bus access
# ---------------------------------------------------------------------

_default_bus: EventBus | None = None
_default_bus_lock = asyncio.Lock()


async def get_event_bus() -> EventBus:
    """Get or initialise the process-wide default event bus."""

    global _default_bus

    async with _default_bus_lock:
        if _default_bus is None:
            _default_bus = EventBus()

        return _default_bus


async def reset_event_bus() -> None:
    """Close and replace the default event bus."""

    global _default_bus

    async with _default_bus_lock:
        if _default_bus is not None:
            await _default_bus.close()

        _default_bus = None


# ---------------------------------------------------------------------
# Convenience event factory
# ---------------------------------------------------------------------

def create_event(
    event_type: str,
    category: EventCategory,
    payload: Any,
    *,
    source: str,
    correlation_id: str | None = None,
    causation_id: str | None = None,
    priority: EventPriority = EventPriority.NORMAL,
    metadata: dict[str, Any] | None = None,
) -> EventEnvelope[Any]:
    """Create a standard event envelope."""

    if not event_type.strip():
        raise ValueError("event_type cannot be empty")

    return EventEnvelope(
        event_type=event_type,
        category=category,
        payload=payload,
        source=source,
        correlation_id=correlation_id,
        causation_id=causation_id,
        priority=priority,
        metadata=metadata or {},
    )


__all__ = [
    "EventCategory",
    "EventPriority",
    "EventDeliveryStatus",
    "EventEnvelope",
    "HandlerResult",
    "EventDeliveryReport",
    "EventSubscription",
    "EventBus",
    "get_event_bus",
    "reset_event_bus",
    "create_event",
]