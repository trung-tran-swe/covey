"""OpenAI-compatible LLM client for summarizing transcripts.

The app talks to any endpoint that implements the OpenAI ``/chat/completions``
protocol (OpenAI, Azure OpenAI, Ollama, LM Studio, vLLM, ...). The network
request runs on a background thread via :class:`SummarizeWorker` so the GUI
stays responsive.
"""

from __future__ import annotations

from typing import Any

import requests
from PySide6.QtCore import QObject, Signal, Slot

# Hard-coded instruction appended to every summarization request (system role).
MARKDOWN_INSTRUCTION = (
    "Summarize the following transcript in Markdown format with "
    "a short title for the transcript, "
    "then the name of participants after the title, "
    "then with a horizontal rule separating from the rest. "
    "Use '-' for bullet points, and '```' for code blocks. "
)


class LLMError(RuntimeError):
    """Raised when the LLM request fails or returns an unexpected payload."""


def summarize_transcript(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    transcript: str,
    timeout: float = 120.0,
) -> str:
    """Send *transcript* to the LLM and return the generated summary text.

    Args:
        base_url: Base URL of the OpenAI-compatible API (e.g. ``.../v1``).
        api_key: Bearer API key.
        model: Model name.
        prompt: The summary-type prompt (user-editable in Settings).
        transcript: The transcript in "txt" format.
        timeout: Request timeout in seconds.

    Returns:
        The model's response text.

    Raises:
        LLMError: On network failure, non-200 response, or malformed payload.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": MARKDOWN_INSTRUCTION},
            {"role": "user", "content": f"{prompt}\n\nTranscript:\n{transcript}"},
        ],
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as e:
        raise LLMError(f"Could not reach the LLM at {url}: {e}") from e

    if response.status_code != 200:
        raise LLMError(
            f"LLM request failed with HTTP {response.status_code}: {response.text[:300]}"
        )

    try:
        data: Any = response.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Unexpected response from the LLM: {e}") from e

    summary = str(content).strip()
    if not summary:
        raise LLMError("The LLM returned an empty summary.")
    return summary


class SummarizeSignals(QObject):
    """Signals emitted by :class:`SummarizeWorker`.

    Created on the GUI thread and connected to GUI slots; Qt's auto-connection
    queues cross-thread emissions.
    """

    finished = Signal(str)  # summary text
    error = Signal(str)  # user-facing error message


class SummarizeWorker(QObject):
    """Runs one LLM summarization request on a background thread.

    Usage:
        worker = SummarizeWorker(base_url, api_key, model, prompt, transcript, signals)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        thread.start()
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        prompt: str,
        transcript: str,
        signals: SummarizeSignals,
        timeout: float = 120.0,
    ):
        super().__init__()
        self.signals = signals
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._prompt = prompt
        self._transcript = transcript
        self._timeout = timeout

    @Slot()  # type: ignore[untyped-decorator]
    def run(self) -> None:
        """Execute the request, emitting ``finished`` or ``error``."""
        try:
            summary = summarize_transcript(
                base_url=self._base_url,
                api_key=self._api_key,
                model=self._model,
                prompt=self._prompt,
                transcript=self._transcript,
                timeout=self._timeout,
            )
        except Exception as e:  # surface any failure to the dialog
            self.signals.error.emit(str(e))
        else:
            self.signals.finished.emit(summary)
