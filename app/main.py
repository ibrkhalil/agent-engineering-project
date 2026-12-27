import json
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langchain.agents.middleware import PIIDetectionError
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from app.agent import build_agent
from app.schemas import ApprovalRequest, ChatRequest, ChatResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as saver:
        app.state.agent = build_agent(checkpointer=saver)
        yield


app = FastAPI(title="Agent Service", lifespan=lifespan)


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def to_response(result: dict, thread_id: str) -> ChatResponse:
    if "__interrupt__" in result:
        return ChatResponse(thread_id=thread_id, status="pending_approval", approval=result["__interrupt__"][0].value)
    return ChatResponse(thread_id=thread_id, answer=result["messages"][-1].content)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Step 8
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    thread_id = req.thread_id or str(uuid4())
    inputs = {"messages": [{"role": "user", "content": req.message}]}
    try:
        result = await app.state.agent.ainvoke(inputs, config_for(thread_id))
    except PIIDetectionError:
        raise HTTPException(status_code=400, detail="Please don't send national ID numbers in chat.")
    return to_response(result, thread_id)


# Step 9: the threads API
@app.post("/threads")
async def create_thread():
    return {"thread_id": str(uuid4())}


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: str):
    state = await app.state.agent.aget_state(config_for(thread_id))
    messages = state.values.get("messages", [])
    return {
        "thread_id": thread_id,
        "waiting_for_approval": bool(state.interrupts),
        "messages": [{"role": m.type, "content": m.content} for m in messages],
    }


# Step 10: streaming with Server-Sent Events
@app.get("/chat/stream")
async def chat_stream(message: str, thread_id: str):
    async def events():
        inputs = {"messages": [{"role": "user", "content": message}]}
        try:
            async for mode, chunk in app.state.agent.astream(
                inputs, config_for(thread_id), stream_mode=["messages", "updates"]
            ):
                if mode == "messages":
                    token, metadata = chunk
                    if metadata["langgraph_node"] == "model" and token.content:
                        yield f"data: {json.dumps(token.content)}\n\n"
                elif "__interrupt__" in chunk:
                    yield f"event: approval\ndata: {json.dumps(chunk['__interrupt__'][0].value)}\n\n"
                elif "tools" in chunk:
                    for msg in chunk["tools"]["messages"]:
                        yield f"event: tool\ndata: {json.dumps(msg.name)}\n\n"
        except PIIDetectionError:
            yield f"event: blocked\ndata: {json.dumps('Please do not send national ID numbers in chat.')}\n\n"
        yield "event: end\ndata: done\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


# Step 11: the chat page
@app.get("/")
async def home():
    return FileResponse("static/chat.html")


# Step 13: the approval API
@app.post("/threads/{thread_id}/approval", response_model=ChatResponse)
async def decide(thread_id: str, body: ApprovalRequest) -> ChatResponse:
    state = await app.state.agent.aget_state(config_for(thread_id))
    if not state.interrupts:
        raise HTTPException(status_code=409, detail="Nothing is waiting for approval in this thread")
    decisions = []
    for action in state.interrupts[0].value["action_requests"]:   # one decision per paused tool call
        if body.decision == "edit":
            args = {**action["args"], **(body.args or {})}
            decisions.append({"type": "edit", "edited_action": {"name": action["name"], "args": args}})
        elif body.decision == "reject":
            decisions.append({"type": "reject", "message": body.message or "A reviewer rejected this action."})
        else:
            decisions.append({"type": "approve"})
    result = await app.state.agent.ainvoke(Command(resume={"decisions": decisions}), config_for(thread_id))
    return to_response(result, thread_id)
