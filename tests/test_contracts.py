"""Everything that crosses a trust boundary: commands, VLM answers, broker messages."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from openai import OpenAIError
from pydantic import ValidationError

from models import RobotAction, RobotCommand, RobotStatus, VlmDecision, utc_now
from robot_consumer import RobotConsumer
from vlm import ATTEMPTS, VlmNavigator

FRAME = np.zeros((240, 320, 3), np.uint8)
VALID = ('{"observation": "Een rode doos", "target": "not_visible", '
         '"target_direction": "none", "moves": ["turn_left", "forward"]}')


@pytest.mark.parametrize("action", [
    {"action": "jump", "duration_s": 0.5},
    {"action": "forward"},
    {"action": "forward", "duration_s": 10},
    {"action": "sense", "duration_s": 1},
    {"action": "forward", "duration_s": 1, "turn_deg": 20},
    {"action": "back_left", "duration_s": 1, "camera_clear": True},
])
def test_unsafe_action_is_rejected(action):
    with pytest.raises(ValidationError):
        RobotAction.model_validate(action)


@pytest.mark.parametrize("answer", [
    "Sure! I will walk forward.",
    VALID.replace("turn_left", "jump"),
    VALID.replace('["turn_left", "forward"]', "[]"),
    VALID.replace('["turn_left", "forward"]', '["forward", 2.0]'),
    VALID.replace("}", ', "duration_s": 10}'),
])
def test_invalid_vlm_answer_is_rejected(answer):
    with pytest.raises(ValidationError):
        VlmDecision.model_validate_json(answer)


class FakeClient:
    """Stands in for OpenAI(); returns or raises the given answers in order."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **_request):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def test_vlm_retries_an_invalid_answer():
    call = VlmNavigator(FakeClient("nonsense", VALID)).decide(FRAME, "")
    assert call.decision.moves == ["turn_left", "forward"]
    assert call.input_tokens == 200     # The failed attempt costs money as well.


def test_vlm_failure_gives_no_decision_instead_of_an_exception():
    call = VlmNavigator(FakeClient(*[OpenAIError("offline")] * ATTEMPTS)).decide(FRAME, "")
    assert call.decision is None
    assert "offline" in call.error


def test_warm_up_fails_before_the_hunt_starts():
    with pytest.raises(ConnectionError):
        VlmNavigator(FakeClient(*["nonsense"] * ATTEMPTS)).warm_up()


# --- Consumer ----------------------------------------------------------------

def make_consumer(executed: list, stop_listener_ready: bool = True) -> RobotConsumer:
    def execute(command):
        executed.append(command.action)
        return RobotStatus(command_id=command.command_id, robot_id="test", status="acknowledged")

    consumer = RobotConsumer(execute, stop=lambda: None)
    if stop_listener_ready:
        consumer._stop_listener_ready.set()
    return consumer


def body(**changes) -> bytes:
    fields = {"robot_id": "test", "action": "forward", "duration_s": 0.5, **changes}
    return RobotCommand(**fields).model_dump_json().encode()


def test_valid_command_is_executed():
    executed = []
    assert make_consumer(executed).handle(body()).status == "acknowledged"
    assert executed == ["forward"]


@pytest.mark.parametrize("changes", [
    {"robot_id": "other"},
    {"created_at": utc_now() - timedelta(minutes=1)},
    {"created_at": utc_now() + timedelta(minutes=1)},
])
def test_command_for_other_dog_or_wrong_time_is_rejected(changes):
    executed = []
    assert make_consumer(executed).handle(body(**changes)).status == "rejected"
    assert executed == []


def test_unreadable_message_is_dropped():
    executed = []
    assert make_consumer(executed).handle(b"{not json") is None
    assert executed == []


def test_no_movement_without_a_working_emergency_stop():
    executed = []
    consumer = make_consumer(executed, stop_listener_ready=False)
    assert consumer.handle(body()).status == "rejected"
    assert consumer.handle(body(action="sense", duration_s=None)).status == "acknowledged"
