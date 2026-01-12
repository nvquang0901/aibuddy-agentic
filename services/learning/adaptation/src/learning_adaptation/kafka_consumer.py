"""Kafka Consumer for real-time event processing."""

import asyncio
import logging
import json
from typing import Any, Callable, Dict, Optional
from datetime import datetime

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.errors import KafkaError

from learning_adaptation.models import (
    InteractionEvent,
    FeedbackEvent,
    AdaptationEvent,
    Feedback,
)
from learning_adaptation.config import settings

logger = logging.getLogger(__name__)


class KafkaEventProcessor:
    """Processes events from Kafka for learning and adaptation."""

    def __init__(
        self,
        feedback_handler: Optional[Callable] = None,
        interaction_handler: Optional[Callable] = None,
    ):
        """Initialize Kafka processor.

        Args:
            feedback_handler: Handler for feedback events
            interaction_handler: Handler for interaction events
        """
        self.feedback_handler = feedback_handler
        self.interaction_handler = interaction_handler

        self.consumer: Optional[AIOKafkaConsumer] = None
        self.producer: Optional[AIOKafkaProducer] = None

        self._running = False
        self._consumer_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start Kafka consumer and producer."""
        try:
            # Initialize consumer
            self.consumer = AIOKafkaConsumer(
                settings.kafka_topics_feedback,
                settings.kafka_topics_interactions,
                bootstrap_servers=settings.kafka_bootstrap_servers,
                group_id=settings.kafka_consumer_group,
                auto_offset_reset="earliest",
                enable_auto_commit=True,
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            )
            await self.consumer.start()
            logger.info(
                f"Kafka consumer started, subscribed to: "
                f"{settings.kafka_topics_feedback}, {settings.kafka_topics_interactions}"
            )

            # Initialize producer
            self.producer = AIOKafkaProducer(
                bootstrap_servers=settings.kafka_bootstrap_servers,
                value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
            )
            await self.producer.start()
            logger.info("Kafka producer started")

            # Start consuming
            self._running = True
            self._consumer_task = asyncio.create_task(self._consume_loop())

        except KafkaError as e:
            logger.error(f"Failed to start Kafka: {e}")
            raise

    async def stop(self):
        """Stop Kafka consumer and producer."""
        self._running = False

        if self._consumer_task:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass

        if self.consumer:
            await self.consumer.stop()
            logger.info("Kafka consumer stopped")

        if self.producer:
            await self.producer.stop()
            logger.info("Kafka producer stopped")

    async def _consume_loop(self):
        """Main consumer loop."""
        try:
            async for message in self.consumer:
                if not self._running:
                    break

                try:
                    await self._process_message(message)
                except Exception as e:
                    logger.error(f"Error processing message: {e}", exc_info=True)

        except asyncio.CancelledError:
            logger.info("Consumer loop cancelled")
        except Exception as e:
            logger.error(f"Consumer loop error: {e}", exc_info=True)

    async def _process_message(self, message):
        """Process a single Kafka message."""
        topic = message.topic
        data = message.value

        logger.debug(f"Received message from {topic}: {data.get('event_type', 'unknown')}")

        if topic == settings.kafka_topics_feedback:
            await self._handle_feedback_event(data)
        elif topic == settings.kafka_topics_interactions:
            await self._handle_interaction_event(data)

    async def _handle_feedback_event(self, data: Dict[str, Any]):
        """Handle feedback event."""
        try:
            event = FeedbackEvent(**data)

            if self.feedback_handler:
                await self.feedback_handler(event.feedback)

            logger.debug(f"Processed feedback event {event.event_id}")

        except Exception as e:
            logger.error(f"Error handling feedback event: {e}")

    async def _handle_interaction_event(self, data: Dict[str, Any]):
        """Handle interaction event."""
        try:
            event = InteractionEvent(**data)

            if self.interaction_handler:
                await self.interaction_handler(event)

            logger.debug(f"Processed interaction event {event.event_id}")

        except Exception as e:
            logger.error(f"Error handling interaction event: {e}")

    async def publish_adaptation_event(
        self,
        adaptation_id: str,
        action: str,
        details: Optional[Dict[str, Any]] = None,
    ):
        """Publish an adaptation event.

        Args:
            adaptation_id: ID of the adaptation
            action: Action performed (applied, created, updated, etc.)
            details: Additional details
        """
        if not self.producer:
            logger.warning("Kafka producer not initialized")
            return

        import uuid
        event = AdaptationEvent(
            event_id=str(uuid.uuid4()),
            adaptation_id=adaptation_id,
            action=action,
            details=details or {},
        )

        try:
            await self.producer.send_and_wait(
                settings.kafka_topics_adaptations,
                event.model_dump(),
            )
            logger.debug(f"Published adaptation event: {event.event_id}")

        except KafkaError as e:
            logger.error(f"Failed to publish adaptation event: {e}")

    async def publish_feedback_event(self, feedback: Feedback):
        """Publish a feedback event.

        Args:
            feedback: Feedback to publish
        """
        if not self.producer:
            logger.warning("Kafka producer not initialized")
            return

        import uuid
        event = FeedbackEvent(
            event_id=str(uuid.uuid4()),
            feedback=feedback,
        )

        try:
            await self.producer.send_and_wait(
                settings.kafka_topics_feedback,
                event.model_dump(),
            )
            logger.debug(f"Published feedback event: {event.event_id}")

        except KafkaError as e:
            logger.error(f"Failed to publish feedback event: {e}")


class LearningScheduler:
    """Scheduler for periodic learning tasks."""

    def __init__(
        self,
        learning_callback: Callable,
        interval_seconds: int = None,
    ):
        """Initialize scheduler.

        Args:
            learning_callback: Async callback for learning
            interval_seconds: Interval between learning runs
        """
        self.learning_callback = learning_callback
        self.interval = interval_seconds or settings.learning_update_interval
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self.last_run: Optional[datetime] = None
        self.next_run: Optional[datetime] = None

    async def start(self):
        """Start the scheduler."""
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info(f"Learning scheduler started with interval {self.interval}s")

    async def stop(self):
        """Stop the scheduler."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Learning scheduler stopped")

    async def _run_loop(self):
        """Main scheduler loop."""
        while self._running:
            try:
                self.next_run = datetime.utcnow()

                # Wait for interval
                await asyncio.sleep(self.interval)

                if not self._running:
                    break

                # Run learning
                logger.info("Running scheduled learning task")
                self.last_run = datetime.utcnow()

                try:
                    await self.learning_callback()
                except Exception as e:
                    logger.error(f"Learning callback error: {e}", exc_info=True)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scheduler loop error: {e}", exc_info=True)
                await asyncio.sleep(60)  # Wait before retry

    async def trigger_now(self):
        """Trigger learning immediately."""
        logger.info("Triggering immediate learning run")
        self.last_run = datetime.utcnow()
        try:
            await self.learning_callback()
        except Exception as e:
            logger.error(f"Immediate learning error: {e}", exc_info=True)
            raise
