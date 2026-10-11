"""Dialog for renaming a speaker label."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)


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
