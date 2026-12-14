import json
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_FILE = ROOT / "web" / "frontend" / "index.html"
sys.path.insert(0, str(ROOT))

from subgraph import graph  # noqa: E402  (imports the agent; API keys stay here on the server)

app = FastAPI(title="ai_debugger")


class RunRequest(BaseModel):
    raw_input: str = Field(min_length=1, max_length=20000)


def to_json_line(obj: dict) -> str:
    return json.dumps(
        obj,
        default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o),
    ) + "\n"


@app.get("/")
def index():
    return FileResponse(FRONTEND_FILE)


@app.post("/api/run")
def run(req: RunRequest):
    def events():
        final_state: dict = {}
        try:
            for update in graph.stream({"raw_input": req.raw_input}, stream_mode="updates"):
                for node, changes in update.items():
                    changes = {k: v for k, v in changes.items() if k != "messages"}
                    final_state.update(changes)
                    yield to_json_line({"type": "update", "node": node, "changes": changes})
            yield to_json_line({"type": "final", "state": final_state})
        except Exception as exc:
            yield to_json_line({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(events(), media_type="application/x-ndjson")
