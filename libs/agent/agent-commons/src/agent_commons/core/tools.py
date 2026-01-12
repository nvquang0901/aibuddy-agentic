"""Parallel tool execution for agents.

Provides utilities for executing multiple tool calls efficiently:
- ParallelToolExecutor: Execute tool calls in parallel
- SmartToolExecutor: Execute with dependency management
- DependencyGraph: Manage tool call dependencies
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ToolCallRequest:
    """A tool call request."""

    tool_name: str
    arguments: Dict[str, Any]
    call_id: Optional[str] = None


@dataclass
class ToolResult:
    """Result of a tool call."""

    tool_name: str
    call_id: Optional[str]
    result: Any
    success: bool = True
    error: Optional[str] = None
    execution_time_ms: float = 0.0

    @property
    def is_success(self) -> bool:
        return self.success and self.error is None


class ExecutionStrategy(str, Enum):
    """Tool execution strategies."""

    SEQUENTIAL = "sequential"  # One at a time
    PARALLEL = "parallel"      # All at once
    BATCHED = "batched"        # In batches


class ParallelToolExecutor:
    """Executes multiple tool calls in parallel.

    This executor runs multiple independent tool calls concurrently
    for better performance.

    Example:
        executor = ParallelToolExecutor(mcp_client=client, max_concurrent=5)

        calls = [
            ToolCallRequest("search", {"query": "python"}),
            ToolCallRequest("calculate", {"expression": "2+2"}),
        ]

        results = await executor.execute_parallel(calls)
        for result in results:
            print(f"{result.tool_name}: {result.result}")
    """

    def __init__(
        self,
        mcp_client=None,
        max_concurrent: int = 10,
        timeout: float = 30.0,
    ):
        """Initialize executor.

        Args:
            mcp_client: MCP client for tool execution
            max_concurrent: Maximum concurrent executions
            timeout: Timeout per tool call in seconds
        """
        self.mcp_client = mcp_client
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def _execute_single(self, tool_call: ToolCallRequest) -> ToolResult:
        """Execute a single tool call with semaphore."""
        start_time = time.time()

        async with self._semaphore:
            try:
                if self.mcp_client:
                    result = await asyncio.wait_for(
                        self.mcp_client.call_tool(
                            tool_call.tool_name,
                            tool_call.arguments,
                        ),
                        timeout=self.timeout,
                    )

                    return ToolResult(
                        tool_name=tool_call.tool_name,
                        call_id=tool_call.call_id,
                        result=result,
                        success=True,
                        execution_time_ms=(time.time() - start_time) * 1000,
                    )
                else:
                    return ToolResult(
                        tool_name=tool_call.tool_name,
                        call_id=tool_call.call_id,
                        result=None,
                        success=False,
                        error="MCP client not configured",
                        execution_time_ms=(time.time() - start_time) * 1000,
                    )

            except asyncio.TimeoutError:
                return ToolResult(
                    tool_name=tool_call.tool_name,
                    call_id=tool_call.call_id,
                    result=None,
                    success=False,
                    error=f"Tool call timed out after {self.timeout}s",
                    execution_time_ms=(time.time() - start_time) * 1000,
                )
            except Exception as e:
                logger.error(f"Tool {tool_call.tool_name} failed: {e}")
                return ToolResult(
                    tool_name=tool_call.tool_name,
                    call_id=tool_call.call_id,
                    result=None,
                    success=False,
                    error=str(e),
                    execution_time_ms=(time.time() - start_time) * 1000,
                )

    async def execute_parallel(
        self,
        tool_calls: List[ToolCallRequest],
    ) -> List[ToolResult]:
        """Execute multiple tool calls in parallel.

        Args:
            tool_calls: List of tool calls to execute

        Returns:
            List of results in same order as input
        """
        if not tool_calls:
            return []

        tasks = [self._execute_single(tc) for tc in tool_calls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Convert exceptions to ToolResults
        processed = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed.append(ToolResult(
                    tool_name=tool_calls[i].tool_name,
                    call_id=tool_calls[i].call_id,
                    result=None,
                    success=False,
                    error=str(result),
                ))
            else:
                processed.append(result)

        return processed

    async def execute_sequential(
        self,
        tool_calls: List[ToolCallRequest],
    ) -> List[ToolResult]:
        """Execute tool calls sequentially.

        Args:
            tool_calls: List of tool calls to execute

        Returns:
            List of results in same order as input
        """
        results = []
        for tc in tool_calls:
            result = await self._execute_single(tc)
            results.append(result)
        return results

    async def execute_batched(
        self,
        tool_calls: List[ToolCallRequest],
        batch_size: int = 5,
    ) -> List[ToolResult]:
        """Execute tool calls in batches.

        Args:
            tool_calls: List of tool calls to execute
            batch_size: Size of each batch

        Returns:
            List of results in same order as input
        """
        results = []

        for i in range(0, len(tool_calls), batch_size):
            batch = tool_calls[i:i + batch_size]
            batch_results = await self.execute_parallel(batch)
            results.extend(batch_results)

        return results

    async def execute(
        self,
        tool_calls: List[ToolCallRequest],
        strategy: ExecutionStrategy = ExecutionStrategy.PARALLEL,
        batch_size: int = 5,
    ) -> List[ToolResult]:
        """Execute tool calls with specified strategy.

        Args:
            tool_calls: List of tool calls
            strategy: Execution strategy
            batch_size: Batch size for batched strategy

        Returns:
            List of results
        """
        if strategy == ExecutionStrategy.SEQUENTIAL:
            return await self.execute_sequential(tool_calls)
        elif strategy == ExecutionStrategy.BATCHED:
            return await self.execute_batched(tool_calls, batch_size)
        else:
            return await self.execute_parallel(tool_calls)


class DependencyGraph:
    """Manages tool call dependencies for optimal execution.

    Allows specifying that certain tool calls depend on others,
    then computes the optimal execution order.

    Example:
        graph = DependencyGraph()

        # Add independent calls
        id1 = graph.add_tool_call(ToolCallRequest("search", {"q": "a"}))
        id2 = graph.add_tool_call(ToolCallRequest("search", {"q": "b"}))

        # Add dependent call
        id3 = graph.add_tool_call(
            ToolCallRequest("combine", {}),
            depends_on=[id1, id2]
        )

        # Get execution order
        batches = graph.get_execution_order()
        # [[id1, id2], [id3]]  - first batch runs in parallel, then id3
    """

    def __init__(self):
        self.nodes: Dict[str, ToolCallRequest] = {}
        self.dependencies: Dict[str, List[str]] = {}  # call_id -> [depends_on_ids]
        self._counter = 0

    def add_tool_call(
        self,
        tool_call: ToolCallRequest,
        depends_on: Optional[List[str]] = None,
    ) -> str:
        """Add a tool call to the graph.

        Args:
            tool_call: The tool call
            depends_on: List of call_ids this depends on

        Returns:
            The call_id
        """
        if not tool_call.call_id:
            self._counter += 1
            tool_call.call_id = f"call_{self._counter}"

        self.nodes[tool_call.call_id] = tool_call
        self.dependencies[tool_call.call_id] = depends_on or []

        return tool_call.call_id

    def get_execution_order(self) -> List[List[str]]:
        """Get optimal execution order (batches of parallel calls).

        Returns:
            List of batches, each batch can run in parallel
        """
        completed = set()
        remaining = set(self.nodes.keys())
        batches = []

        while remaining:
            # Find all calls with satisfied dependencies
            ready = []
            for call_id in remaining:
                deps = self.dependencies.get(call_id, [])
                if all(d in completed for d in deps):
                    ready.append(call_id)

            if not ready:
                # Circular dependency or error
                logger.error("Circular dependency detected")
                ready = list(remaining)  # Force execution

            batches.append(ready)
            completed.update(ready)
            remaining -= set(ready)

        return batches


class SmartToolExecutor:
    """Intelligent tool executor with dependency management.

    Combines ParallelToolExecutor with DependencyGraph for
    optimal execution of dependent tool calls.

    Example:
        executor = SmartToolExecutor(mcp_client=client)

        # Add calls with dependencies
        id1 = executor.add_call("fetch_data", {"source": "a"})
        id2 = executor.add_call("fetch_data", {"source": "b"})
        id3 = executor.add_call("combine", {"inputs": []}, depends_on=[id1, id2])

        # Execute respecting dependencies
        results = await executor.execute_all()
    """

    def __init__(
        self,
        mcp_client=None,
        max_concurrent: int = 10,
        timeout: float = 30.0,
    ):
        self.executor = ParallelToolExecutor(mcp_client, max_concurrent, timeout)
        self.graph = DependencyGraph()
        self._results: Dict[str, ToolResult] = {}

    def add_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        depends_on: Optional[List[str]] = None,
    ) -> str:
        """Add a tool call with optional dependencies.

        Args:
            tool_name: Name of the tool
            arguments: Tool arguments
            depends_on: List of call_ids this depends on

        Returns:
            The call_id for this call
        """
        tool_call = ToolCallRequest(tool_name=tool_name, arguments=arguments)
        return self.graph.add_tool_call(tool_call, depends_on)

    async def execute_all(self) -> Dict[str, ToolResult]:
        """Execute all tool calls respecting dependencies.

        Returns:
            Dict mapping call_id to result
        """
        batches = self.graph.get_execution_order()

        for batch in batches:
            # Get tool calls for this batch
            calls = [self.graph.nodes[call_id] for call_id in batch]

            # Execute batch in parallel
            results = await self.executor.execute_parallel(calls)

            # Store results
            for result in results:
                if result.call_id:
                    self._results[result.call_id] = result

        return self._results

    def get_result(self, call_id: str) -> Optional[ToolResult]:
        """Get result for a specific call."""
        return self._results.get(call_id)

    def clear(self) -> None:
        """Clear all calls and results."""
        self.graph = DependencyGraph()
        self._results = {}
