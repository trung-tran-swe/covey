"""Dialog for summarizing the current transcript with an LLM."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from covey.config.settings import DEFAULT_SUMMARY_PROMPTS, Settings
from covey.core.summarizer import SummarizeSignals, SummarizeWorker

MARKDOWN_CSS_PATH = Path(__file__).with_name("markdown.css")


def _load_markdown_css() -> str:
    """Read the Markdown preview stylesheet from the package directory.

    The CSS styles the preview's QTextDocument, not the widget, so it cannot
    live in styles.qss (which only reaches widget chrome).
    """
    try:
        return MARKDOWN_CSS_PATH.read_text(encoding="utf-8")
    except OSError as e:
        raise RuntimeError(f"Could not read Markdown stylesheet: {MARKDOWN_CSS_PATH}") from e


class SummarizeDialog(QDialog):
    """Summarize the current transcript with an OpenAI-compatible LLM.

    The dialog is free-floating (non-modal): the user picks a summary type (its
    prompt is configured in Settings) and clicks *Summarize* to run the request
    on a background thread. The finished summary is automatically saved to a
    Markdown file (``<audio stem>.<type>.md``) next to the audio/transcript
    file. The output editor shows a Markdown preview.

    Summary files are named ``<audio stem>.<summary type with spaces replaced
    by dashes>.md`` and live next to the audio/transcript file. When the dialog
    opens — and whenever the summary type is switched and it is safe to do so —
    the file for the selected type is auto-loaded if it exists.
    """

    def __init__(
        self,
        settings: Settings,
        transcript: str,
        parent: QWidget | None = None,
        base_path: str | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Summarize Transcript")
        self.setMinimumSize(560, 480)
        self._settings = settings
        self._transcript = transcript
        self._base_path = base_path

        self._summary = ""
        # File the current summary was loaded from / saved to. None when the
        # content is a fresh, unsaved LLM generation (never clobbered by
        # switching the summary type).
        self._loaded_file: Path | None = None
        # Summary shown before the latest Summarize click — restored if the
        # request fails so a re-summarize never discards existing content.
        self._previous_summary = ""
        self._previous_loaded_file: Path | None = None
        self._worker: SummarizeWorker | None = None
        self._worker_thread: QThread | None = None

        layout = QVBoxLayout(self)

        # --- Summary type choice and action ---
        # The combo and button share one row. The stretch between them is a
        # dynamic gap: it absorbs the extra width as the dialog is resized,
        # keeping the combo left-aligned and the button right-aligned.
        type_row = QHBoxLayout()
        self._summarize_btn = QPushButton("Summarize")
        self._summarize_btn.setObjectName("summarizeButton")
        self._summarize_btn.clicked.connect(self._on_summarize)
        type_row.addWidget(self._summarize_btn)

        self._type_combo = QComboBox()
        prompts = settings.llm_summary_prompts or DEFAULT_SUMMARY_PROMPTS
        for name in prompts:
            self._type_combo.addItem(name)
        self._type_combo.setCurrentIndex(0)  # the default is selected
        type_row.addWidget(self._type_combo)
        type_row.addStretch(1)

        # --- Elapsed-time counter (bottom) ---
        # Runs and is visible only while a summarization request is in flight.
        self._elapsed_seconds = 0
        self._elapsed_label = QLabel("Elapsed: 00:00")
        self._elapsed_label.setObjectName("elapsedLabel")
        self._elapsed_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._elapsed_label.hide()
        type_row.addWidget(self._elapsed_label)
        # Timer for updating the elapsed time label
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)

        layout.addLayout(type_row)

        # --- Output: Markdown preview ---
        self._markdown_css = _load_markdown_css()
        self._output = QTextEdit()
        self._output.setObjectName("summaryOutput")
        self._output.setReadOnly(True)
        self._output.setPlaceholderText(
            "The summary will appear here and be saved to <audio>.<summary type>.md"
        )
        layout.addWidget(self._output, 1)

        # Auto-load the summary file for the initially selected type.
        self._type_combo.currentTextChanged.connect(self._on_type_changed)
        self._on_type_changed(self._type_combo.currentText())

        # Restore the dialog's own size and position (saved when it closes).
        saved = QSettings().value("summarize_dialog/geometry")
        if saved is not None:
            self.restoreGeometry(saved)

    # ------------------------------------------------------------------
    # Markdown preview
    # ------------------------------------------------------------------

    def _set_markdown(self, text: str) -> None:
        """Render *text* in the preview editor with the document CSS applied."""
        doc = self._output.document()
        doc.setDefaultStyleSheet(self._markdown_css)
        if not text:
            doc.clear()
            return
        doc.setMarkdown(text)
        # Qt's Markdown importer writes character formats directly and drops the
        # document stylesheet, so re-parse the generated HTML for the CSS to
        # apply. The dialog keeps the Markdown source itself for saving, so the
        # document's HTML representation is only ever used for display.
        doc.setHtml(doc.toHtml())

    # ------------------------------------------------------------------
    # Summary file handling
    # ------------------------------------------------------------------

    def _summary_file_path(self, type_name: str) -> Path | None:
        """Return the expected summary file path for *type_name*, or None.

        The name follows the convention ``<audio stem>.<summary type with
        spaces replaced by dashes>.md`` next to the audio/transcript file.
        Returns None when no audio/transcript path was provided.
        """
        if not self._base_path:
            return None
        base = Path(self._base_path)
        dashed = type_name.strip().replace(" ", "-")
        return base.parent / f"{base.stem}.{dashed}.md"

    def _default_save_path(self) -> Path:
        """Default save location — the summary file for the selected type.

        Falls back to the home directory when no audio/transcript path is set.
        """
        path = self._summary_file_path(self._type_combo.currentText())
        if path is not None:
            return path
        dashed = self._type_combo.currentText().strip().replace(" ", "-")
        return Path.home() / f"{dashed}.md"

    def _on_type_changed(self, type_name: str) -> None:
        """Auto-load the summary file for *type_name* when it is safe to switch.

        The file is loaded when the editor holds no summary for the previous
        type, or when the current content is already backed by a saved file —
        so a fresh, unsaved summary is never clobbered by switching types.
        """
        if self._summary and self._loaded_file is None:
            return  # keep the unsaved summary for the previous type

        self._loaded_file = None
        file_path = self._summary_file_path(type_name)
        if file_path is not None and file_path.is_file():
            try:
                content = file_path.read_text(encoding="utf-8")
            except OSError as e:
                QMessageBox.warning(self, "Load Error", f"Could not load {file_path.name}: {e}")
                self._summary = ""
                self._output.clear()
                return
            self._summary = content
            self._set_markdown(content)
            self._loaded_file = file_path
        else:
            self._summary = ""
            self._output.clear()

    def _sync_summary_types(self) -> None:
        """Refresh the summary-type list from the current (live) settings.

        Picks up summary types added or renamed in Settings while the dialog
        stays open, while preserving the current selection when it still
        exists. Falls back to the first type (loading its file) when the
        previously selected type is gone.
        """
        prompts = self._settings.llm_summary_prompts or DEFAULT_SUMMARY_PROMPTS
        names = list(prompts)
        existing = [self._type_combo.itemText(i) for i in range(self._type_combo.count())]
        if existing == names:
            return

        current = self._type_combo.currentText()
        self._type_combo.blockSignals(True)
        self._type_combo.clear()
        self._type_combo.addItems(names)
        index = self._type_combo.findText(current)
        self._type_combo.setCurrentIndex(index if index >= 0 else 0)
        self._type_combo.blockSignals(False)
        if index < 0:
            self._on_type_changed(self._type_combo.currentText())

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_summarize(self) -> None:
        """Send the transcript + selected prompt to the LLM on a background thread.

        The LLM configuration (base URL, API key, model, summary prompts) is
        read from the live :class:`Settings` at request time, so changes made
        in Settings → Preferences while this dialog stays open take effect.
        """
        # Reflect summary types added or renamed in Settings after opening.
        self._sync_summary_types()

        base_url = self._settings.llm_base_url.strip()
        api_key = self._settings.llm_api_key
        model = self._settings.llm_model.strip()
        if not base_url or not api_key or not model:
            QMessageBox.warning(
                self,
                "LLM Not Configured",
                "Please configure the LLM base URL, API key, and model name in "
                "Settings → Preferences before summarizing.",
            )
            return

        type_name = self._type_combo.currentText()
        prompts = self._settings.llm_summary_prompts or DEFAULT_SUMMARY_PROMPTS
        prompt = prompts.get(type_name, "")

        # Remember what is currently shown so a failed request can restore it.
        self._previous_summary = self._summary
        self._previous_loaded_file = self._loaded_file

        self._summary = ""
        self._loaded_file = None
        self._set_markdown("")
        self._summarize_btn.setEnabled(False)
        self._type_combo.setEnabled(False)

        signals = SummarizeSignals()
        self._worker = SummarizeWorker(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            transcript=self._transcript,
            signals=signals,
        )
        signals.finished.connect(self._on_summary_ready)
        signals.error.connect(self._on_summary_error)

        self._worker_thread = QThread(self)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker_thread.start()
        self._start_elapsed_timer()

    def _on_summary_ready(self, summary: str) -> None:
        """Display the received summary, auto-save it, and stop the timer."""
        self._summary = summary
        self._set_markdown(summary)
        self._auto_save_summary()
        self._summarize_btn.setEnabled(True)
        self._type_combo.setEnabled(True)
        self._stop_elapsed_timer()
        self._cleanup_thread()

    def _on_summary_error(self, message: str) -> None:
        QMessageBox.critical(self, "Summarize Error", message)
        # Restore the summary shown before this attempt — a failed re-summarize
        # must not discard a loaded or previously generated summary.
        self._summary = self._previous_summary
        self._loaded_file = self._previous_loaded_file
        self._set_markdown(self._summary)
        self._summarize_btn.setEnabled(True)
        self._type_combo.setEnabled(True)
        self._stop_elapsed_timer()
        self._cleanup_thread()

    def _auto_save_summary(self) -> None:
        """Write the current summary to its default Markdown file.

        Called automatically when a summarization finishes. The file is the
        summary file for the selected type (``<audio stem>.<type>.md``), or
        the home directory when no audio or transcript file is open.
        """
        if not self._summary:
            return
        file_path = self._default_save_path()
        try:
            file_path.write_text(self._summary, encoding="utf-8")
        except OSError as e:
            QMessageBox.critical(self, "Save Error", f"Could not save file: {e}")
            return
        self._loaded_file = file_path

    # ------------------------------------------------------------------
    # Elapsed-time counter
    # ------------------------------------------------------------------

    def _on_elapsed_tick(self) -> None:
        """Update the elapsed-time label once per second."""
        self._elapsed_seconds += 1
        hours, rem = divmod(self._elapsed_seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            text = f"{hours}:{minutes:02d}:{seconds:02d}"
        else:
            text = f"{minutes:02d}:{seconds:02d}"
        self._elapsed_label.setText(f"Elapsed: {text}")

    def _start_elapsed_timer(self) -> None:
        """Reset, show, and start the elapsed-time counter."""
        self._elapsed_seconds = 0
        self._elapsed_label.setText("Elapsed: 00:00")
        self._elapsed_label.show()
        self._elapsed_timer.start(1000)

    def _stop_elapsed_timer(self) -> None:
        """Stop and hide the elapsed-time counter (summarization finished)."""
        if self._elapsed_timer is not None:
            self._elapsed_timer.stop()
        self._elapsed_label.hide()

    # ------------------------------------------------------------------
    # Window geometry persistence
    # ------------------------------------------------------------------

    def _save_geometry(self) -> None:
        """Persist the dialog's size and position for the next launch."""
        settings = QSettings()
        settings.setValue("summarize_dialog/geometry", self.saveGeometry())
        settings.sync()

    # ------------------------------------------------------------------
    # Thread lifecycle
    # ------------------------------------------------------------------

    def _cleanup_thread(self) -> None:
        """Stop and discard the finished worker thread."""
        if self._worker_thread is not None:
            self._worker_thread.quit()
            self._worker_thread.wait()
            self._worker_thread = None
            self._worker = None

    def _shutdown_worker(self) -> None:
        """Wait for an in-flight request before the dialog closes.

        Bounded by the HTTP request timeout; shows a wait cursor meanwhile.
        """
        thread = self._worker_thread
        if thread is not None and thread.isRunning():
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                thread.quit()
                thread.wait()
            finally:
                QApplication.restoreOverrideCursor()

    def reject(self) -> None:
        self._shutdown_worker()
        self._stop_elapsed_timer()
        self._save_geometry()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        self._shutdown_worker()
        self._stop_elapsed_timer()
        self._save_geometry()
        super().closeEvent(event)
