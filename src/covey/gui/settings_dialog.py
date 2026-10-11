"""Dialog for editing application settings.

The widget layout lives in ``settings_dialog.ui`` so it can be edited with Qt
Designer and reloaded without touching this module. This module only loads that
form and binds its widgets to the :class:`~covey.config.settings.Settings`
model.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

from PySide6.QtCore import QFile, QIODevice, QObject
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QWidget,
)

from covey.config.settings import (
    DEFAULT_SUMMARY_PROMPTS,
    Settings,
    save_hf_token_to_env,
    save_llm_api_key_to_env,
)

# Qt Designer form that defines the dialog's layout. Shipped as package data
# (see [tool.setuptools.package-data] in pyproject.toml).
_UI_PATH = Path(__file__).with_name("settings_dialog.ui")

_ChildWidget = TypeVar("_ChildWidget", bound=QObject)


def _child(parent: QObject, kind: type[_ChildWidget], name: str) -> _ChildWidget:
    """Return the named widget of ``kind`` from the loaded form.

    Widget names are owned by the .ui file, so a missing child means the form
    and this module have drifted apart — fail loudly instead of at first use.
    """
    widget = parent.findChild(kind, name)
    if widget is None:
        raise RuntimeError(f"Widget '{name}' is missing from {_UI_PATH.name}")
    return widget


class SettingsDialog(QDialog):
    """Dialog for editing application settings."""

    def __init__(self, settings: Settings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self._prompts: dict[str, str] = dict(
            settings.llm_summary_prompts or DEFAULT_SUMMARY_PROMPTS
        )
        # Summary type whose prompt the editor shows; set when binding values.
        self._current_type: str | None = None

        self._build_ui()
        self._bind_values()

    # ------------------------------------------------------------------
    # UI construction and binding
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        """Load the Qt Designer form and adopt its widgets."""
        ui_file = QFile(str(_UI_PATH))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise FileNotFoundError(f"Could not open UI file: {_UI_PATH}")
        try:
            form = QUiLoader().load(ui_file)
        finally:
            ui_file.close()

        self.setWindowTitle(form.windowTitle())
        self.setMinimumWidth(460)
        self.resize(form.size())

        # Installing the form's top-level layout on the dialog reparents the
        # layout and every widget it manages, so the temporary form widget can
        # be discarded afterwards.
        layout = form.layout()
        if layout is None:
            raise RuntimeError(f"{_UI_PATH.name} has no top-level layout")
        self.setLayout(layout)
        form.deleteLater()

        self._model_combo = _child(self, QComboBox, "modelSizeComboBox")
        self._device_combo = _child(self, QComboBox, "deviceComboBox")
        self._hf_token_edit = _child(self, QLineEdit, "hfTokenLineEdit")
        self._llm_url_edit = _child(self, QLineEdit, "llmUrlLineEdit")
        self._llm_key_edit = _child(self, QLineEdit, "apiKeyLineEdit")
        self._llm_model_edit = _child(self, QLineEdit, "modelLineEdit")
        self._llm_type_combo = _child(self, QComboBox, "summaryTypeComboBox")
        self._llm_prompt_edit = _child(self, QPlainTextEdit, "promptPlainTextEdit")

        button_box = _child(self, QDialogButtonBox, "buttonBox")
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

    def _bind_values(self) -> None:
        """Populate the widgets from the settings being edited."""
        self._model_combo.setCurrentText(self._settings.model_size)
        self._device_combo.setCurrentText(self._settings.device)

        if self._settings.hf_token:
            self._hf_token_edit.setText(self._settings.hf_token)
            self._hf_token_edit.setToolTip(
                "Token is set. Leave unchanged to keep, or edit to update."
            )

        self._llm_url_edit.setText(self._settings.llm_base_url)
        if self._settings.llm_api_key:
            self._llm_key_edit.setText(self._settings.llm_api_key)
            self._llm_key_edit.setToolTip(
                "API key is set. Leave unchanged to keep, or edit to update."
            )
        self._llm_model_edit.setText(self._settings.llm_model)

        for name in self._prompts:
            self._llm_type_combo.addItem(name)

        # addItem() already selected the first type without emitting signals, so
        # initialize the prompt editor manually; later switches keep edits.
        self._current_type = self._llm_type_combo.currentText()
        self._llm_prompt_edit.setPlainText(self._prompts.get(self._current_type, ""))
        self._llm_type_combo.currentTextChanged.connect(self._on_summary_type_changed)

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
