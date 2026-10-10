"""GUI dialogs for the covey application."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from covey.config.settings import (
    DEFAULT_SUMMARY_PROMPTS,
    Settings,
    save_hf_token_to_env,
    save_llm_api_key_to_env,
)
from covey.core.summarizer import SummarizeSignals, SummarizeWorker


class RenameSpeakerDialog(QDialog):
    """Dialog for renaming a speaker label — defaults to this segment only."""

    def __init__(
            self,
            current_speaker: str | None,
            other_speakers: set[str] | None = None,
            parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Rename Speaker")
        self.setMinimumWidth(350)

        display_name = current_speaker or "Unknown"

        layout = QVBoxLayout(self)

        # Instruction
        layout.addWidget(QLabel(f"Rename <b>{display_name}</b> to:"))

        # Editable combo — pick from other speakers or type a custom name
        self._name_combo = QComboBox()
        self._name_combo.setEditable(True)
        if other_speakers:
            for name in sorted(other_speakers):
                self._name_combo.addItem(name)
            self._name_combo.setCurrentText("")
        else:
            self._name_combo.setCurrentText(display_name)
        self._name_combo.lineEdit().selectAll()
        self._name_combo.setInsertPolicy(QComboBox.NoInsert)
        layout.addWidget(self._name_combo)

        # Optional: apply to all instances
        self._all_checkbox = QCheckBox("Apply to all instances of this speaker")
        self._all_checkbox.setChecked(False)
        layout.addWidget(self._all_checkbox)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def speaker_name(self) -> str:
        """Return the new speaker name entered by the user."""
        return str(self._name_combo.currentText()).strip()

    def scope(self) -> str:
        """Return 'all' or 'segment' depending on the checkbox."""
        return "all" if self._all_checkbox.isChecked() else "segment"


class SettingsDialog(QDialog):
    """Dialog for editing application settings."""

    def __init__(self, settings: Settings, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(460)
        self._settings = settings

        layout = QVBoxLayout(self)

        form = QFormLayout()

        self._model_combo = QComboBox()
        self._model_combo.addItems(["tiny", "base", "small", "medium", "large-v3"])
        self._model_combo.setCurrentText(settings.model_size)
        form.addRow("Model size:", self._model_combo)

        self._device_combo = QComboBox()
        self._device_combo.addItems(["auto", "cpu", "cuda"])
        self._device_combo.setCurrentText(settings.device)
        form.addRow("Device:", self._device_combo)

        self._hf_token_edit = QLineEdit()
        self._hf_token_edit.setEchoMode(QLineEdit.Password)
        self._hf_token_edit.setPlaceholderText("hf_...")
        if settings.hf_token:
            self._hf_token_edit.setText(settings.hf_token)
            self._hf_token_edit.setToolTip(
                "Token is set. Leave unchanged to keep, or edit to update."
            )
        else:
            self._hf_token_edit.setToolTip(
                "HuggingFace token for speaker diarization (pyannote models).\n"
                "Get one at https://huggingface.co/settings/tokens"
            )
        form.addRow("HF Token:", self._hf_token_edit)

        layout.addLayout(form)

        # --- LLM (OpenAI-compatible) ---
        llm_group = QGroupBox("LLM (OpenAI-compatible)")
        llm_form = QFormLayout(llm_group)

        self._llm_url_edit = QLineEdit(settings.llm_base_url)
        self._llm_url_edit.setPlaceholderText("https://api.openai.com/v1")
        self._llm_url_edit.setToolTip(
            "Base URL of an OpenAI-compatible API — e.g. OpenAI, Azure OpenAI,\n"
            "Ollama (http://localhost:11434/v1), LM Studio, vLLM, ..."
        )
        llm_form.addRow("Base LLM URL:", self._llm_url_edit)

        self._llm_key_edit = QLineEdit()
        self._llm_key_edit.setEchoMode(QLineEdit.Password)
        self._llm_key_edit.setPlaceholderText("sk-...")
        if settings.llm_api_key:
            self._llm_key_edit.setText(settings.llm_api_key)
            self._llm_key_edit.setToolTip(
                "API key is set. Leave unchanged to keep, or edit to update."
            )
        else:
            self._llm_key_edit.setToolTip("API key for the LLM provider.")
        llm_form.addRow("LLM API key:", self._llm_key_edit)

        self._llm_model_edit = QLineEdit(settings.llm_model)
        self._llm_model_edit.setPlaceholderText("gpt-4o-mini")
        self._llm_model_edit.setToolTip("Model name, e.g. gpt-4o-mini or llama3")
        llm_form.addRow("LLM model name:", self._llm_model_edit)

        layout.addWidget(llm_group)

        # --- Summary types ---
        prompts_group = QGroupBox("Summary types")
        prompts_layout = QVBoxLayout(prompts_group)
        prompts_form = QFormLayout()

        self._llm_type_combo = QComboBox()
        self._prompts = dict(settings.llm_summary_prompts or DEFAULT_SUMMARY_PROMPTS)
        for name in self._prompts:
            self._llm_type_combo.addItem(name)
        prompts_form.addRow("Type:", self._llm_type_combo)

        self._llm_prompt_edit = QPlainTextEdit()
        self._llm_prompt_edit.setPlaceholderText(
            "Prompt for the selected summary type — sent to the LLM with the transcript."
        )
        self._llm_prompt_edit.setMinimumHeight(120)
        prompts_form.addRow("Prompt:", self._llm_prompt_edit)

        prompts_layout.addLayout(prompts_form)
        layout.addWidget(prompts_group)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Track the currently displayed prompt so edits are kept when switching.
        # addItem() already selected the first type without emitting signals, so
        # initialize the prompt editor manually.
        self._current_type: str | None = None
        self._llm_type_combo.currentTextChanged.connect(self._on_summary_type_changed)
        self._current_type = self._llm_type_combo.currentText()
        self._llm_prompt_edit.setPlainText(self._prompts.get(self._current_type, ""))

    # ------------------------------------------------------------------
    # Summary-type prompt editing
    # ------------------------------------------------------------------

    def _on_summary_type_changed(self, text: str) -> None:
        """Save the previous prompt and load the newly selected type's prompt."""
        if self._current_type is not None:
            self._prompts[self._current_type] = self._llm_prompt_edit.toPlainText()
        self._current_type = text
        self._llm_prompt_edit.setPlainText(self._prompts.get(text, ""))

    def accept(self) -> None:
        """Save settings to disk and close the dialog."""
        self._settings.model_size = self._model_combo.currentText()
        self._settings.device = self._device_combo.currentText()
        token = self._hf_token_edit.text().strip()
        self._settings.hf_token = token or None

        # LLM settings
        if self._current_type is not None:
            self._prompts[self._current_type] = self._llm_prompt_edit.toPlainText()
        self._settings.llm_base_url = self._llm_url_edit.text().strip()
        api_key = self._llm_key_edit.text().strip()
        self._settings.llm_api_key = api_key or None
        self._settings.llm_model = self._llm_model_edit.text().strip()
        self._settings.llm_summary_prompts = dict(self._prompts)

        try:
            self._settings.save()
            save_hf_token_to_env(token or None)
            save_llm_api_key_to_env(api_key or None)
        except Exception as e:  # surface any persistence failure to the user
            QMessageBox.critical(self, "Save Error", f"Could not save settings: {e}")
            return
        super().accept()

    def _on_accept(self) -> None:
        """Validate and accept (connected to button box)."""
        self.accept()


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

        # --- Summary type choice ---
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Summary type:"))
        self._type_combo = QComboBox()
        prompts = settings.llm_summary_prompts or DEFAULT_SUMMARY_PROMPTS
        for name in prompts:
            self._type_combo.addItem(name)
        self._type_combo.setCurrentIndex(0)  # the default is selected
        type_row.addWidget(self._type_combo, 1)
        layout.addLayout(type_row)

        # --- Action buttons ---
        btn_row = QHBoxLayout()
        self._summarize_btn = QPushButton("Summarize")
        self._summarize_btn.setObjectName("summarizeButton")
        self._summarize_btn.clicked.connect(self._on_summarize)
        btn_row.addWidget(self._summarize_btn)

        btn_row.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        # --- Output: Markdown preview ---
        self._output = QTextEdit()
        self._output.setReadOnly(True)
        self._output.setPlaceholderText("The summary will appear here as a Markdown preview.")
        layout.addWidget(self._output, 1)

        # --- Elapsed-time counter (bottom) ---
        # Runs and is visible only while a summarization request is in flight.
        self._elapsed_seconds = 0
        self._elapsed_label = QLabel("Elapsed: 00:00")
        self._elapsed_label.setObjectName("elapsedLabel")
        self._elapsed_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._elapsed_label.hide()
        layout.addWidget(self._elapsed_label)
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)

        # Auto-load the summary file for the initially selected type.
        self._type_combo.currentTextChanged.connect(self._on_type_changed)
        self._on_type_changed(self._type_combo.currentText())

        # Restore the dialog's own size and position (saved when it closes).
        saved = QSettings().value("summarize_dialog/geometry")
        if saved is not None:
            self.restoreGeometry(saved)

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
            self._output.setMarkdown(content)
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
        self._output.setMarkdown("")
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
        self._output.setMarkdown(summary)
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
        self._output.setMarkdown(self._summary)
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
