from queue import Empty, SimpleQueue
from typing import Any

from wind_agent.schemas import AgentAnswer, RunEvent


def run_question(application: Any, question: str) -> tuple[AgentAnswer, list[RunEvent]]:
    """Run an Agent query while buffering worker-thread progress events."""
    event_queue: SimpleQueue[RunEvent] = SimpleQueue()
    answer = application.ask(question, on_event=event_queue.put)
    events: list[RunEvent] = []
    while True:
        try:
            events.append(event_queue.get_nowait())
        except Empty:
            return answer, events
