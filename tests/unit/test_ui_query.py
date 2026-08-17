from concurrent.futures import ThreadPoolExecutor
from threading import current_thread

from wind_agent.schemas import AgentAnswer, RunEvent
from wind_agent.ui.query import run_question


class ThreadedEventApplication:
    def ask(self, question, on_event):
        def emit_from_worker():
            on_event(RunEvent(kind="database", message="正在查询告警记录"))
            return current_thread().name

        with ThreadPoolExecutor(max_workers=1) as executor:
            self.worker_thread_name = executor.submit(emit_from_worker).result()
        return AgentAnswer(answer=f"已处理：{question}")


def test_run_question_buffers_worker_events_for_main_thread_rendering():
    application = ThreadedEventApplication()

    answer, events = run_question(application, "查询 T06")

    assert application.worker_thread_name.startswith("ThreadPoolExecutor")
    assert answer.answer == "已处理：查询 T06"
    assert events == [RunEvent(kind="database", message="正在查询告警记录")]
