# gRPC Service Definitions

Option B: Use gRPC instead of HTTP for inter-service communication.

## Benefits

| Metric | HTTP/JSON | gRPC |
|--------|-----------|------|
| Latency | ~50-100ms | ~20-50ms |
| Payload size | Larger (JSON text) | Smaller (Protobuf binary) |
| Streaming | SSE (one-way) | Bidirectional |
| Type safety | Runtime | Compile-time |

## Setup

### 1. Install dependencies

```bash
pip install grpcio grpcio-tools
```

### 2. Generate Python code

```bash
cd libs/grpc/protos
python -m grpc_tools.protoc \
    -I. \
    --python_out=../generated \
    --grpc_python_out=../generated \
    agent_service.proto
```

### 3. Server implementation example

```python
import grpc
from concurrent import futures
from generated import agent_service_pb2, agent_service_pb2_grpc

class AgentServicer(agent_service_pb2_grpc.AgentServiceServicer):
    async def Query(self, request, context):
        # Process query
        response = await self.agent.process(
            message=request.query,
            session_id=request.session_id,
            history=[
                {"role": m.role, "content": m.content}
                for m in request.history
            ]
        )
        return agent_service_pb2.QueryResponse(
            response=response,
            session_id=request.session_id,
            agent="tutor"
        )

    async def QueryStream(self, request, context):
        async for chunk in self.agent.stream(request.query):
            yield agent_service_pb2.QueryChunk(
                content=chunk,
                index=idx,
                is_final=False
            )
        yield agent_service_pb2.QueryChunk(is_final=True)

# Start server
server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=10))
agent_service_pb2_grpc.add_AgentServiceServicer_to_server(
    AgentServicer(), server
)
server.add_insecure_port('[::]:50051')
await server.start()
```

### 4. Client usage

```python
import grpc
from generated import agent_service_pb2, agent_service_pb2_grpc

async def call_agent(query: str, history: list):
    async with grpc.aio.insecure_channel('agent-tutor:50051') as channel:
        stub = agent_service_pb2_grpc.AgentServiceStub(channel)

        response = await stub.Query(
            agent_service_pb2.QueryRequest(
                query=query,
                session_id="session-123",
                history=[
                    agent_service_pb2.ChatMessage(role=m["role"], content=m["content"])
                    for m in history
                ]
            )
        )
        return response.response
```

## Migration Strategy

1. **Phase 1**: Keep HTTP, add gRPC as optional
2. **Phase 2**: Internal services use gRPC, external API remains HTTP
3. **Phase 3**: Full gRPC with HTTP gateway for external clients

## Services Defined

| Service | Description | Priority |
|---------|-------------|----------|
| `AgentService` | Individual agent endpoints | High |
| `OrchestratorService` | Message routing | High |
| `HistoryService` | Shared history (Option C) | Medium |

## Environment Variables

```env
# Enable gRPC mode
USE_GRPC=true
GRPC_PORT=50051

# Agent URLs for gRPC
AGENT_TUTOR_GRPC=agent-tutor:50051
AGENT_TTNT_GRPC=agent-ttnt:50051
ORCHESTRATOR_GRPC=orchestrator:50050
```
