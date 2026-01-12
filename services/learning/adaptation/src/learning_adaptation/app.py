"""FastAPI Application for Learning and Adaptation Service."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import redis.asyncio as redis

# Use shared database library
from database import DatabaseConnection, get_db_config

from learning_adaptation.config import settings
from learning_adaptation.models import (
    SubmitFeedbackRequest,
    SubmitFeedbackResponse,
    GetAdaptationsRequest,
    GetAdaptationsResponse,
    LearningStatusResponse,
    Feedback,
    FeedbackType,
    LearningPattern,
    Adaptation,
)
from learning_adaptation.feedback import FeedbackService
from learning_adaptation.learning_engine import LearningEngine
from learning_adaptation.adaptation import AdaptationManager
from learning_adaptation.kafka_consumer import KafkaEventProcessor, LearningScheduler

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class HealthCheckFilter(logging.Filter):
    """Filter out health check endpoint logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and ("GET" in message or "HEAD" in message):
            return False
        return True


# Filter out health check logs from uvicorn access logs
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

# Global service instances
db_connection: Optional[DatabaseConnection] = None
redis_client: Optional[redis.Redis] = None
feedback_service: Optional[FeedbackService] = None
learning_engine: Optional[LearningEngine] = None
adaptation_manager: Optional[AdaptationManager] = None
kafka_processor: Optional[KafkaEventProcessor] = None
learning_scheduler: Optional[LearningScheduler] = None


async def run_learning_cycle():
    """Run a complete learning cycle."""
    if not feedback_service or not learning_engine or not adaptation_manager:
        logger.warning("Services not initialized for learning cycle")
        return

    try:
        # Get recent feedback
        since = datetime.utcnow() - timedelta(hours=24)
        feedbacks = await feedback_service.get_recent_feedback(
            limit=settings.learning_batch_size
        )

        if feedbacks:
            # Learn patterns
            patterns = await learning_engine.learn_from_feedback(feedbacks)

            # Create adaptations from patterns
            for pattern in patterns:
                await adaptation_manager.create_adaptation_from_pattern(pattern)

            logger.info(
                f"Learning cycle completed: {len(feedbacks)} feedbacks, "
                f"{len(patterns)} patterns"
            )

    except Exception as e:
        logger.error(f"Learning cycle error: {e}", exc_info=True)


async def handle_feedback_event(feedback: Feedback):
    """Handle incoming feedback event from Kafka."""
    if feedback_service:
        # Store feedback if not already stored
        existing = await feedback_service.get_feedback(feedback.id)
        if not existing:
            await feedback_service.collection.insert_one(feedback.model_dump())
            logger.debug(f"Stored feedback from Kafka: {feedback.id}")


async def handle_interaction_event(event):
    """Handle incoming interaction event from Kafka."""
    if learning_engine:
        await learning_engine.store_interaction(event)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global db_connection, redis_client
    global feedback_service, learning_engine, adaptation_manager
    global kafka_processor, learning_scheduler

    logger.info("Starting Learning and Adaptation Service...")

    # Initialize MongoDB using shared database library
    try:
        db_config = get_db_config()
        db_connection = DatabaseConnection(db_config)
        db = await db_connection.connect()
        logger.info(f"Connected to MongoDB: {db_config.database_name}")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        raise

    # Initialize Redis
    try:
        redis_client = redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        await redis_client.ping()
        logger.info("Connected to Redis")
    except Exception as e:
        logger.warning(f"Failed to connect to Redis: {e}. Continuing without cache.")
        redis_client = None

    # Initialize services
    feedback_service = FeedbackService(db, redis_client)
    await feedback_service.initialize()

    learning_engine = LearningEngine(db, redis_client)
    await learning_engine.initialize()

    adaptation_manager = AdaptationManager(db, learning_engine, redis_client)
    await adaptation_manager.initialize()

    # Initialize Kafka processor
    try:
        kafka_processor = KafkaEventProcessor(
            feedback_handler=handle_feedback_event,
            interaction_handler=handle_interaction_event,
        )
        await kafka_processor.start()
    except Exception as e:
        logger.warning(f"Failed to start Kafka processor: {e}. Continuing without Kafka.")
        kafka_processor = None

    # Initialize learning scheduler
    learning_scheduler = LearningScheduler(run_learning_cycle)
    await learning_scheduler.start()

    logger.info("Learning and Adaptation Service started successfully")

    yield

    # Cleanup
    logger.info("Shutting down Learning and Adaptation Service...")

    if learning_scheduler:
        await learning_scheduler.stop()

    if kafka_processor:
        await kafka_processor.stop()

    if redis_client:
        await redis_client.close()

    if db_connection:
        await db_connection.disconnect()

    logger.info("Learning and Adaptation Service stopped")


# Create FastAPI app
app = FastAPI(
    title="Learning and Adaptation Service",
    description="Feedback collection, pattern learning, and response adaptation",
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware - use configured origins from environment
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
logger.info(f"CORS configured with origins: {settings.get_cors_origins()}")


# =============================================================================
# Health & Status Endpoints
# =============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": settings.service_name}


@app.get("/metadata")
async def get_metadata():
    """Get service metadata."""
    return {
        "service": settings.service_name,
        "version": "0.1.0",
        "features": [
            "feedback_collection",
            "pattern_learning",
            "prompt_adaptation",
            "kafka_streaming",
        ],
    }


@app.get("/status", response_model=LearningStatusResponse)
async def get_status():
    """Get learning system status."""
    if not feedback_service or not learning_engine or not adaptation_manager:
        raise HTTPException(status_code=503, detail="Services not initialized")

    feedback_stats = await feedback_service.compute_stats()
    learning_stats = await learning_engine.get_learning_stats()
    adaptation_stats = await adaptation_manager.get_adaptation_stats()

    return LearningStatusResponse(
        total_feedback=feedback_stats.total_feedback,
        total_patterns=learning_stats["total_patterns"],
        total_adaptations=adaptation_stats["total_adaptations"],
        active_patterns=learning_stats["active_patterns"],
        active_adaptations=adaptation_stats["active_adaptations"],
        last_learning_run=learning_scheduler.last_run if learning_scheduler else None,
        next_learning_run=learning_scheduler.next_run if learning_scheduler else None,
        feedback_stats=feedback_stats,
    )


# =============================================================================
# Feedback Endpoints
# =============================================================================

@app.post("/feedback", response_model=SubmitFeedbackResponse)
async def submit_feedback(
    request: SubmitFeedbackRequest,
    background_tasks: BackgroundTasks,
):
    """Submit user feedback."""
    if not feedback_service:
        raise HTTPException(status_code=503, detail="Feedback service not initialized")

    feedback = await feedback_service.submit_feedback(request)

    # Publish to Kafka in background
    if kafka_processor:
        background_tasks.add_task(kafka_processor.publish_feedback_event, feedback)

    return SubmitFeedbackResponse(
        feedback_id=feedback.id,
        status="received",
        message="Feedback recorded successfully",
    )


@app.get("/feedback/{feedback_id}")
async def get_feedback(feedback_id: str):
    """Get feedback by ID."""
    if not feedback_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    feedback = await feedback_service.get_feedback(feedback_id)
    if not feedback:
        raise HTTPException(status_code=404, detail="Feedback not found")

    return feedback


@app.get("/feedback/message/{message_id}")
async def get_feedback_for_message(message_id: str):
    """Get all feedback for a message."""
    if not feedback_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    feedbacks = await feedback_service.get_feedback_for_message(message_id)
    return {"feedbacks": feedbacks, "count": len(feedbacks)}


@app.get("/feedback/user/{user_id}")
async def get_user_feedback(user_id: str, limit: int = 50):
    """Get feedback from a user."""
    if not feedback_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    feedbacks = await feedback_service.get_user_feedback(user_id, limit=limit)
    return {"feedbacks": feedbacks, "count": len(feedbacks)}


@app.get("/feedback/stats")
async def get_feedback_stats(user_id: Optional[str] = None):
    """Get feedback statistics."""
    if not feedback_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    stats = await feedback_service.compute_stats(user_id=user_id)
    return stats


# =============================================================================
# Adaptation Endpoints
# =============================================================================

@app.post("/adapt", response_model=GetAdaptationsResponse)
async def get_adaptations(request: GetAdaptationsRequest):
    """Get and apply adaptations to a prompt."""
    if not adaptation_manager:
        raise HTTPException(status_code=503, detail="Adaptation service not initialized")

    result = await adaptation_manager.apply_adaptations(
        prompt=request.prompt,
        user_id=request.user_id,
        agent_id=request.agent_id,
        session_id=request.session_id,
        context=request.context,
    )

    return GetAdaptationsResponse(
        result=result,
        patterns_matched=len(result.applied_adaptations),
        adaptations_applied=len(result.applied_adaptations),
    )


@app.get("/adaptations")
async def list_adaptations(
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    active_only: bool = True,
):
    """List adaptations."""
    if not adaptation_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    adaptations = await adaptation_manager.get_adaptations(
        user_id=user_id,
        agent_id=agent_id,
        active_only=active_only,
    )
    return {"adaptations": adaptations, "count": len(adaptations)}


@app.delete("/adaptations/{adaptation_id}")
async def deactivate_adaptation(adaptation_id: str):
    """Deactivate an adaptation."""
    if not adaptation_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    success = await adaptation_manager.deactivate_adaptation(adaptation_id)
    if not success:
        raise HTTPException(status_code=404, detail="Adaptation not found")

    return {"status": "deactivated", "adaptation_id": adaptation_id}


# =============================================================================
# Pattern Endpoints
# =============================================================================

@app.get("/patterns")
async def list_patterns(
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    pattern_type: Optional[str] = None,
    active_only: bool = True,
):
    """List learning patterns."""
    if not learning_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")

    from learning_adaptation.models import PatternType

    pt = None
    if pattern_type:
        try:
            pt = PatternType(pattern_type)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid pattern type: {pattern_type}")

    patterns = await learning_engine.get_patterns(
        user_id=user_id,
        agent_id=agent_id,
        pattern_type=pt,
        active_only=active_only,
    )
    return {"patterns": patterns, "count": len(patterns)}


@app.delete("/patterns/{pattern_id}")
async def deactivate_pattern(pattern_id: str):
    """Deactivate a pattern."""
    if not learning_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")

    success = await learning_engine.deactivate_pattern(pattern_id)
    if not success:
        raise HTTPException(status_code=404, detail="Pattern not found")

    return {"status": "deactivated", "pattern_id": pattern_id}


# =============================================================================
# Learning Control Endpoints
# =============================================================================

@app.post("/learn/trigger")
async def trigger_learning(background_tasks: BackgroundTasks):
    """Trigger an immediate learning cycle."""
    if not learning_scheduler:
        raise HTTPException(status_code=503, detail="Scheduler not initialized")

    background_tasks.add_task(learning_scheduler.trigger_now)

    return {
        "status": "triggered",
        "message": "Learning cycle started in background",
    }


@app.post("/learn/refresh-adaptations")
async def refresh_adaptations(background_tasks: BackgroundTasks):
    """Refresh adaptations from patterns."""
    if not adaptation_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    async def refresh():
        count = await adaptation_manager.refresh_adaptations_from_patterns()
        logger.info(f"Refreshed {count} adaptations")

    background_tasks.add_task(refresh)

    return {
        "status": "triggered",
        "message": "Adaptation refresh started in background",
    }


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "learning_adaptation.app:app",
        host="0.0.0.0",
        port=settings.service_port,
        reload=settings.debug,
    )
