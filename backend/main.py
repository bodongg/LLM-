import asyncio
import logging
import os
from contextlib import asynccontextmanager
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from retrieval import LookupUnavailable, Source, find_source

logger = logging.getLogger("uvicorn.error")


class QuestionInput(BaseModel):
    prompt: Annotated[str, Field(min_length=1, max_length=500)]

    @field_validator("prompt")
    @classmethod
    def prompt_has_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a question before running the model.")
        return value


class AnalyzeInput(QuestionInput):
    generated: Annotated[list[str], Field(max_length=25)]
    lookup_id: UUID | None = None
    single_sentence: bool = False


# Pin the evidence to a run so later token steps cannot pick up different passages.
lookups: dict[UUID, tuple[float, str, Source]] = {}
lookup_lock = Lock()


def load_model(model_name: str):
    # Delay heavyweight imports so /health can answer during startup.
    from model import LanguageModel

    return LanguageModel(model_name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_name = os.environ.get("MODEL_NAME", "gpt2")
    app.state.model = None
    app.state.status = "loading"

    async def initialize():
        try:
            app.state.model = await asyncio.to_thread(load_model, app.state.model_name)
            app.state.status = "ready"
        except Exception:
            app.state.status = "error"
            logger.exception("Could not load %s", app.state.model_name)

    loading = asyncio.create_task(initialize())
    try:
        yield
    finally:
        await loading


app = FastAPI(title="LLM Visualizer", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
async def health(request: Request):
    state = request.app.state
    return {
        "status": state.status,
        "model": state.model_name,
        "supports_sources": bool(state.model and state.model.tokenizer.chat_template),
    }


@app.post("/sources")
def sources(data: QuestionInput, request: Request):
    state = request.app.state
    if state.status != "ready":
        raise HTTPException(503, detail="Wait for the local model to finish loading before finding sources.")
    if not state.model.tokenizer.chat_template:
        raise HTTPException(422, detail="Source-backed answers require an instruction model such as Qwen.")

    try:
        source = find_source(data.prompt)
    except LookupUnavailable:
        raise HTTPException(502, detail="Source lookup is temporarily unavailable. Try again shortly.") from None
    if source is None:
        raise HTTPException(404, detail="I couldn’t find a source passage that answered this question.")

    lookup_id = uuid4()
    with lookup_lock:
        if len(lookups) >= 64:
            del lookups[next(iter(lookups))]
        lookups[lookup_id] = (monotonic() + 1800, data.prompt, source)
    return {"id": lookup_id, "source": source}


@app.post("/analyze")
def analyze(data: AnalyzeInput, request: Request):
    state = request.app.state
    if state.status != "ready":
        message = (
            f"{state.model_name} is still loading. Retrying shortly…"
            if state.status == "loading"
            else f"Could not load {state.model_name}. Check the backend terminal."
        )
        raise HTTPException(503, detail={"code": state.status, "message": message})

    from model import PromptTooLongError

    source = None
    if data.lookup_id:
        with lookup_lock:
            lookup = lookups.get(data.lookup_id)
        if not lookup or lookup[0] <= monotonic() or lookup[1] != data.prompt:
            raise HTTPException(422, detail="The source lookup expired or belongs to another question. Run the question again.")
        if not state.model.tokenizer.chat_template:
            raise HTTPException(422, detail="Source-backed answers require an instruction model such as Qwen.")
        source = lookup[2]

    try:
        return state.model.analyze(data.prompt, data.generated, source, single_sentence=data.single_sentence)
    except PromptTooLongError as error:
        raise HTTPException(422, detail=str(error)) from None
    except KeyError:
        raise HTTPException(
            422, detail="Send the exact picked.text strings from this model in generated."
        ) from None
