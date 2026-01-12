"""
WebSocket Chat Endpoint
ws://host/ws/chat
"""
import time
import json
import asyncio
from typing import Optional, Dict, Any
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
import structlog

from .manager import ConnectionManager, get_connection_manager
from app.config.performance_config import get_performance_config

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["websocket"])


class WebSocketMessageHandler:
    """
    Handles WebSocket messages for chat streaming.

    Message types:
    - query: User query to process
    - ping: Heartbeat ping
    """

    def __init__(
        self,
        manager: ConnectionManager,
        session_id: str,
        websocket: WebSocket
    ):
        self.manager = manager
        self.session_id = session_id
        self.websocket = websocket
        self._agent = None

    async def handle_message(self, data: Dict[str, Any]):
        """
        Route message to appropriate handler.

        Args:
            data: Parsed message data
        """
        msg_type = data.get("type", "")

        if msg_type == "query":
            await self.handle_query(data.get("data", {}))
        elif msg_type == "ping":
            await self.handle_ping()
        else:
            logger.warning(
                "unknown_message_type",
                session_id=self.session_id,
                msg_type=msg_type
            )
            await self.manager.send_error(
                self.session_id,
                "unknown_type",
                f"Unknown message type: {msg_type}"
            )

    async def handle_query(self, data: Dict[str, Any]):
        """
        Handle user query message.

        Expected data format:
        {
            "query": "User question",
            "subject": "ttnt",
            "history": [{"role": "user", "content": "..."}],
            "metadata": {}
        }
        """
        start_time = time.time()
        query = data.get("query", "")
        subject = data.get("subject", "")
        history = data.get("history", [])
        metadata = data.get("metadata", {})

        if not query:
            await self.manager.send_error(
                self.session_id,
                "invalid_query",
                "Query cannot be empty"
            )
            return

        logger.info(
            "ws_query_received",
            session_id=self.session_id,
            subject=subject,
            query_length=len(query)
        )

        try:
            # Get agent
            agent = await self._get_agent(subject)

            # Prepare input
            input_data = {
                "query": query,
                "session_id": self.session_id,
                "subject": subject,
                "messages": history,
                "metadata": metadata
            }

            # Stream response
            total_tokens = 0
            if agent:
                async for chunk in agent.stream(input_data):
                    if chunk:
                        await self.manager.send_stream(
                            self.session_id,
                            chunk,
                            is_final=False
                        )
                        total_tokens += len(chunk.split())
            else:
                # Fallback response
                response = f"Xin chào! Bạn đã hỏi: {query}"
                await self.manager.send_stream(
                    self.session_id,
                    response,
                    is_final=True
                )
                total_tokens = len(response.split())

            # Send done
            latency_ms = (time.time() - start_time) * 1000
            await self.manager.send_done(
                self.session_id,
                total_tokens=total_tokens,
                latency_ms=round(latency_ms, 2)
            )

            logger.info(
                "ws_query_completed",
                session_id=self.session_id,
                total_tokens=total_tokens,
                latency_ms=round(latency_ms, 2)
            )

        except Exception as e:
            logger.error(
                "ws_query_error",
                session_id=self.session_id,
                error=str(e)
            )
            await self.manager.send_error(
                self.session_id,
                type(e).__name__,
                str(e)
            )

    async def handle_ping(self):
        """Handle ping message for heartbeat"""
        self.manager.update_ping(self.session_id)
        await self.manager.send_pong(self.session_id)

    async def _get_agent(self, subject: str):
        """Get agent for subject"""
        if self._agent:
            return self._agent

        try:
            from agents.registry import get_agent
            self._agent = get_agent(subject) if subject else None
        except ImportError:
            logger.warning("agent_registry_not_available")
            self._agent = None

        return self._agent


@router.websocket("/ws/chat")
async def websocket_chat(
    websocket: WebSocket,
    session_id: str = Query(..., description="Session ID"),
    user_id: str = Query(default="", description="User ID"),
    subject: str = Query(default="", description="Subject code")
):
    """
    WebSocket endpoint for real-time chat streaming.

    Connection URL: ws://host/ws/chat?session_id=xxx&user_id=yyy&subject=ttnt

    Client → Server Messages:
    - query: {"type": "query", "data": {"query": "...", "subject": "...", "history": []}}
    - ping: {"type": "ping"}

    Server → Client Messages:
    - stream: {"type": "stream", "data": {"content": "...", "is_final": false}}
    - done: {"type": "done", "data": {"total_tokens": 10, "latency_ms": 150.5}}
    - error: {"type": "error", "data": {"error": "...", "message": "..."}}
    - pong: {"type": "pong"}
    """
    manager = get_connection_manager()

    # Accept connection
    connected = await manager.connect(
        websocket,
        session_id,
        user_id=user_id,
        subject=subject
    )

    if not connected:
        return

    handler = WebSocketMessageHandler(manager, session_id, websocket)

    try:
        # Start heartbeat monitoring
        await manager.start_cleanup_task()

        # Get configurable timeout (Task 3.3.1)
        perf_config = get_performance_config()
        receive_timeout = perf_config.ws_receive_timeout if perf_config.feature_ws_timeout_optimization_enabled else 60

        while True:
            # Receive message
            try:
                raw_data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=float(receive_timeout)  # Configurable timeout (Task 3.3.1)
                )
            except asyncio.TimeoutError:
                # Send ping to check connection
                await manager.send_json(session_id, {"type": "ping"})
                continue

            # Parse JSON
            try:
                data = json.loads(raw_data)
            except json.JSONDecodeError as e:
                await manager.send_error(
                    session_id,
                    "invalid_json",
                    f"Invalid JSON: {str(e)}"
                )
                continue

            # Handle message
            await handler.handle_message(data)

    except WebSocketDisconnect:
        logger.info("websocket_client_disconnected", session_id=session_id)
    except Exception as e:
        logger.error(
            "websocket_error",
            session_id=session_id,
            error=str(e)
        )
    finally:
        manager.disconnect(session_id)


@router.get("/ws/health")
async def websocket_health():
    """Health check for WebSocket endpoint"""
    manager = get_connection_manager()
    return {
        "status": "healthy",
        "endpoint": "/ws/chat",
        "protocol": "WebSocket",
        "active_connections": manager.active_connections
    }
