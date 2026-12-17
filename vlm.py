"""The slow reasoner: a vision-language model that picks direction and order."""
import base64
import time
from dataclasses import dataclass

import cv2
import numpy as np
from openai import OpenAI, OpenAIError

from config import (VLM_API_KEY, VLM_BASE_URL, VLM_MODEL, VLM_PRICE_INPUT, VLM_PRICE_OUTPUT,
                    VLM_REASONING_EFFORT, VLM_TIMEOUT_SECONDS)
from models import VlmDecision

ATTEMPTS = 2
LOAD_TIMEOUT_SECONDS = 600.0    # A local model may have to be read from disk first.

SYSTEM_PROMPT = """You are the navigator of a small robot dog that searches an arena of 2 x 2 m
for ONE SMALL BLUE BLOCK (about 5 cm). Large brightly coloured boxes are obstacles and the block
may be hidden behind one. The image comes from a camera 12 cm above the floor.

Choose the next moves, executed in order. The dog looks again after every move.
- forward: walk about 20 cm straight ahead
- turn_left / turn_right: turn about 35 degrees while walking a short arc forward

Rules:
- A sensor measures distance. Trust the given distance, not your own estimate.
- Never plan forward as first move when the path is reported as blocked.
- To pass an obstacle: turn to its free side, walk forward past it, then turn back behind it.
  Use 4 or 5 moves for this.
- If nothing blocks the way and there is no blue, go to the side with the most unexplored area.
- Only report the target if you really see a small blue block. A box of another colour is no target.

Fill the fields in this order:
- observation: one short sentence in Dutch about what you see
- target: not_visible, far or near
- target_direction: none, left, center or right
- moves: 1 to 5 moves"""


@dataclass(frozen=True)
class VlmCall:
    decision: VlmDecision | None   # None: no valid answer, the caller falls back.
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * VLM_PRICE_INPUT
                + self.output_tokens * VLM_PRICE_OUTPUT) / 1_000_000


def response_format() -> dict:
    return {"type": "json_schema",
            "json_schema": {"name": "navigation", "strict": True,
                            "schema": VlmDecision.model_json_schema()}}


class VlmNavigator:
    def __init__(self, client: OpenAI | None = None):
        if not VLM_MODEL:
            raise ValueError("VLM_MODEL ontbreekt in .env")
        self._client = client or OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY,
                                        max_retries=0)
        self._options = ({"reasoning_effort": VLM_REASONING_EFFORT}
                         if VLM_REASONING_EFFORT else {})

    def warm_up(self) -> None:
        """Load the model and prove that it answers in the right form, before the dog moves."""
        call = self.decide(np.zeros((240, 320, 3), np.uint8), "Test.", LOAD_TIMEOUT_SECONDS)
        if call.decision is None:
            raise ConnectionError(f"VLM {VLM_MODEL} op {VLM_BASE_URL} werkt niet: {call.error}")

    def decide(self, frame: np.ndarray, situation: str,
               timeout_s: float = VLM_TIMEOUT_SECONDS) -> VlmCall:
        """Ask for a decision. Network errors and invalid answers never raise."""
        _, jpeg = cv2.imencode(".jpg", frame)
        image_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": situation},
                {"type": "image_url", "image_url": {"url": image_url}}]},
        ]
        started = time.monotonic()
        tokens_in = tokens_out = 0
        error = ""
        for _ in range(ATTEMPTS):
            try:
                response = self._client.chat.completions.create(
                    model=VLM_MODEL, messages=messages, temperature=0, timeout=timeout_s,
                    response_format=response_format(), **self._options)
                if response.usage:
                    tokens_in += response.usage.prompt_tokens
                    tokens_out += response.usage.completion_tokens
                decision = VlmDecision.model_validate_json(
                    response.choices[0].message.content or "")
                return VlmCall(decision, time.monotonic() - started, tokens_in, tokens_out)
            except (OpenAIError, ValueError) as exception:
                error = f"{type(exception).__name__}: {str(exception)[:200]}"
        return VlmCall(None, time.monotonic() - started, tokens_in, tokens_out, error)
