from __future__ import annotations

import queue
import threading


class SpeechWorker:
    def __init__(self, enabled: bool = True, rate: int = 165, volume: float = 1.0) -> None:
        self.enabled = enabled
        self.rate = rate
        self.volume = volume
        self.messages: queue.Queue[str | None] = queue.Queue()
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        if enabled:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def speak(self, text: str) -> None:
        message = text.strip()
        if self.enabled and message:
            self.messages.put(message)

    def close(self) -> None:
        if self.thread is not None:
            self.messages.put(None)
            self.thread.join(timeout=3.0)

    def _run(self) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            while True:
                message = self.messages.get()
                if message is None:
                    break
                engine.say(message)
                engine.runAndWait()
            engine.stop()
        except Exception as error:
            self.error = str(error)
