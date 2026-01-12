"""Agent iteration repository."""

from datetime import datetime
from typing import Optional, List

from database.repositories.base import BaseRepository
from database.models import AgentIteration


class IterationRepository(BaseRepository[AgentIteration]):
    """Repository for agent iteration logging."""

    collection_name = "agent_iterations"

    async def log_iteration(self, iteration: AgentIteration) -> str:
        """Log a new agent iteration.

        Args:
            iteration: AgentIteration to log

        Returns:
            Iteration ID
        """
        doc = iteration.model_dump(by_alias=True)
        return await self.insert_one(doc)

    async def start_iteration(
        self,
        conversation_id: str,
        message_id: str,
        iteration_number: int,
        thought: Optional[str] = None,
    ) -> AgentIteration:
        """Start a new iteration and log it.

        Args:
            conversation_id: Conversation ID
            message_id: Message ID triggering iteration
            iteration_number: Iteration sequence number
            thought: Initial thought/reasoning

        Returns:
            Created AgentIteration
        """
        iteration = AgentIteration(
            conversation_id=conversation_id,
            message_id=message_id,
            iteration_number=iteration_number,
            thought=thought,
            status="running",
        )

        await self.log_iteration(iteration)
        return iteration

    async def complete_iteration(
        self,
        iteration_id: str,
        observation: Optional[str] = None,
        status: str = "success",
    ) -> bool:
        """Mark iteration as complete.

        Args:
            iteration_id: Iteration ID
            observation: Observation/result from action
            status: Final status

        Returns:
            True if updated
        """
        now = datetime.utcnow()

        # Get start time for duration calculation
        doc = await self.find_by_id(iteration_id)
        duration_ms = None
        if doc and "started_at" in doc:
            started_at = doc["started_at"]
            if isinstance(started_at, datetime):
                duration_ms = (now - started_at).total_seconds() * 1000

        return await self.update_one(
            {"_id": iteration_id},
            {
                "$set": {
                    "observation": observation,
                    "completed_at": now,
                    "duration_ms": duration_ms,
                    "status": status,
                }
            }
        )

    async def update_iteration_action(
        self,
        iteration_id: str,
        tool_name: str,
        tool_input: dict,
        tool_output: Optional[any] = None,
    ) -> bool:
        """Update iteration with action details.

        Args:
            iteration_id: Iteration ID
            tool_name: Tool that was called
            tool_input: Input to the tool
            tool_output: Output from the tool

        Returns:
            True if updated
        """
        return await self.update_one(
            {"_id": iteration_id},
            {
                "$set": {
                    "action": {
                        "tool_name": tool_name,
                        "tool_input": tool_input,
                        "tool_output": tool_output,
                    }
                }
            }
        )

    async def update_iteration_status(
        self,
        iteration_id: str,
        status: str,
    ) -> bool:
        """Update iteration status.

        Args:
            iteration_id: Iteration ID
            status: New status

        Returns:
            True if updated
        """
        return await self.update_one(
            {"_id": iteration_id},
            {"$set": {"status": status}}
        )

    async def get_iterations(
        self,
        message_id: str,
    ) -> List[AgentIteration]:
        """Get all iterations for a message.

        Args:
            message_id: Message ID

        Returns:
            List of iterations sorted by number
        """
        docs = await self.find_many(
            {"message_id": message_id},
            sort=[("iteration_number", 1)],
        )
        return [AgentIteration(**doc) for doc in docs]

    async def get_iterations_by_conversation(
        self,
        conversation_id: str,
        limit: int = 100,
    ) -> List[AgentIteration]:
        """Get all iterations for a conversation.

        Args:
            conversation_id: Conversation ID
            limit: Maximum iterations

        Returns:
            List of iterations
        """
        docs = await self.find_many(
            {"conversation_id": conversation_id},
            sort=[("started_at", -1)],
            limit=limit,
        )
        return [AgentIteration(**doc) for doc in docs]

    async def get_latest_iteration(
        self,
        message_id: str,
    ) -> Optional[AgentIteration]:
        """Get the latest iteration for a message.

        Args:
            message_id: Message ID

        Returns:
            Latest iteration if exists
        """
        docs = await self.find_many(
            {"message_id": message_id},
            sort=[("iteration_number", -1)],
            limit=1,
        )
        if docs:
            return AgentIteration(**docs[0])
        return None

    async def get_running_iterations(
        self,
        conversation_id: Optional[str] = None,
    ) -> List[AgentIteration]:
        """Get all currently running iterations.

        Args:
            conversation_id: Optional conversation filter

        Returns:
            List of running iterations
        """
        filter_dict = {"status": "running"}
        if conversation_id:
            filter_dict["conversation_id"] = conversation_id

        docs = await self.find_many(
            filter_dict,
            sort=[("started_at", 1)],
        )
        return [AgentIteration(**doc) for doc in docs]
