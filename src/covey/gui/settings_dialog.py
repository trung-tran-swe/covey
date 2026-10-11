"""Dialog for editing application settings."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from covey.config.settings import (
    DEFAULT_SUMMARY_PROMPTS,
    Settings,
    save_hf_token_to_env,
    save_llm_api_key_to_env,
)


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
