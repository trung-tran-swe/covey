"""Main window — the primary GUI for Covey."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QSettings, QThread, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from covey import __version__
from covey.config.settings import Settings
from covey.core.dataclasses import SegmentData, TranscriptionResult
from covey.core.pipeline import PipelineSignals, PipelineWorker
from covey.core.timestamps import format_timestamp
from covey.formatters.json import JsonFormatter
from covey.formatters.text import TxtFormatter, parse_transcript_txt
from covey.gui.file_association import (
    AUDIO_EXTENSIONS,
    TRANSCRIPT_EXTENSIONS,
    find_sibling,
)
from covey.gui.rename_speaker_dialog import RenameSpeakerDialog
from covey.gui.settings_dialog import SettingsDialog
from covey.gui.summarize_dialog import SummarizeDialog
from covey.gui.widgets import AudioPlayer, ProgressPanel, TranscriptView

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        self._transcription: TranscriptionResult | None = None
        self._summarize_dialog: SummarizeDialog | None = None

        # Transcription pipeline 
        self._worker: PipelineWorker | None = None
        self._worker_thread: QThread | None = None

        # Playing audio from self._audio_path
        self._audio_player = AudioPlayer(self)
        self._audio_player.playback_finished.connect(self._on_playback_finished)
        # Whether audio playback is currently in progress.
        self._playing = False

        # Path to the audio file currently loaded in the window.
        self._audio_path: str | None = None
        # Path to the saved transcript associated with the loaded audio file,
        # if one has been written to disk (used for reloading and saving edits).
        self._transcription_path: str | None = None

        # UI widgets
        self._speaker_label: QLabel | None = None
        self._speaker_combo: QComboBox | None = None

        # Timer for polling the audio playback position.
        self._playback_poll_timer = QTimer(self)
        self._playback_poll_timer.setInterval(200)
        self._playback_poll_timer.timeout.connect(self._poll_playback_position)
        self._highlighted_row: int | None = None

        # Progress reporting (surfaced through the status bar).
        self._current_stage: str = ""
        self._diarization_skipped = False

        self._setup_ui()
        self._setup_menu()
        self.setWindowTitle("Covey")
        self._restore_geometry()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(8)

        # --- Action bar (Start / Stop  ...  speaker filter) ---
        action_layout = QHBoxLayout()

        self._start_btn = QPushButton("Start")
        self._start_btn.setObjectName("startButton")
        self._start_btn.setToolTip("Start transcription")
        self._start_btn.clicked.connect(self._on_start)
        action_layout.addWidget(self._start_btn)
        self._start_btn.setEnabled(False)  # disabled until an audio file is selected

        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setObjectName("stopButton")
        self._stop_btn.setToolTip("Stop transcription or playback")
        self._stop_btn.clicked.connect(self._on_stop)
        self._stop_btn.setEnabled(False)
        action_layout.addWidget(self._stop_btn)

        # --- Speaker filter (shown only for diarized transcripts) ---
        action_layout.addStretch()
        self._speaker_label = QLabel("Speakers:")
        action_layout.addWidget(self._speaker_label)
        self._speaker_combo = QComboBox()
        self._speaker_combo.addItem("All")
        self._speaker_combo.currentTextChanged.connect(self._on_speaker_filter_changed)
        action_layout.addWidget(self._speaker_combo)
        self._speaker_label.setVisible(False)
        self._speaker_combo.setVisible(False)

        main_layout.addLayout(action_layout)

        # --- Transcript view ---
        self._transcript_view = TranscriptView()
        self._transcript_view.segment_clicked.connect(self._on_segment_clicked)
        self._transcript_view.speaker_clicked.connect(self._on_speaker_clicked)
        main_layout.addWidget(self._transcript_view, 1)

        # --- Progress panel ---
        self._progress_panel = ProgressPanel()
        main_layout.addWidget(self._progress_panel)

        # --- Status bar ---
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready")

        # Permanent right-side labels: opened file, model, device
        self._file_name_label = QLabel()
        self._file_name_label.setObjectName("badgeLabel")
        self._file_name_label.setVisible(False)
        self._model_label = QLabel()
        self._model_label.setObjectName("badgeLabel")
        self._device_label = QLabel()
        self._device_label.setObjectName("badgeLabel")
        self._status_bar.addPermanentWidget(self._file_name_label)
        self._status_bar.addPermanentWidget(self._model_label)
        self._status_bar.addPermanentWidget(self._device_label)
        self._update_badges(self.settings.model_size, self.settings.device)

    def _setup_menu(self) -> None:
        menu_bar = self.menuBar()

        # File menu
        file_menu = menu_bar.addMenu("&File")
        self._open_action = file_menu.addAction("&Open...", self._on_browse)
        self._open_action.setToolTip("Open an audio recording and its transcription")
        self._import_action = file_menu.addAction("&Import...", self._on_import)
        self._import_action.setToolTip("Import a transcription and its audio recording")
        self._summarize_action = file_menu.addAction("&Summarize...", self._on_summarize)
        self._summarize_action.setToolTip("Summarize the current transcription with an LLM")
        self._summarize_action.setEnabled(False)
        file_menu.addSeparator()
        exit_action = file_menu.addAction("E&xit", self.close)
        exit_action.setToolTip("Quit Covey")

        # Settings menu
        settings_menu = menu_bar.addMenu("&Settings")
        settings_menu.addAction("&Preferences...", self._on_settings)

        # Help menu
        help_menu = menu_bar.addMenu("&Help")
        help_menu.addAction("&About", self._on_about)

    # ------------------------------------------------------------------
    # Window geometry persistence
    # ------------------------------------------------------------------

    def _restore_geometry(self) -> None:
        """Restore the saved window size and position, if any.

        Uses QSettings (organization/app name set in ``create_app``) so the
        window placement survives restarts. Called before the window is shown;
        falls back to the default size when nothing was saved or the saved
        geometry is unusable (e.g. the monitor is no longer connected).
        """
        saved = QSettings().value("main_window/geometry")
        if saved is None or not self.restoreGeometry(saved):
            self.resize(600, 400)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        """Persist the window size and position before closing."""
        settings = QSettings()
        settings.setValue("main_window/geometry", self.saveGeometry())
        settings.sync()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Slots — file operations
    # ------------------------------------------------------------------

    def _on_browse(self) -> None:
        """Open an audio file and its matching transcription, if any."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Audio File",
            str(self._current_folder()),
            "Audio Files (*.wav *.mp3 *.m4a *.flac *.ogg *.opus *.aac *.wma);;All Files (*)",
        )
        if not file_path:
            return

        path = Path(file_path)
        if self._paths_equal(path, self._audio_path):
            return  # already open

        # Close the current transcription (if any), then open the new audio.
        self._close_transcription()
        self._open_audio(path)

        # Load the matching transcription from the same folder,
        # trying extensions in order of preference.
        sibling = find_sibling(path, TRANSCRIPT_EXTENSIONS)
        if sibling is not None:
            if self._load_transcription(sibling) is not None:
                self._status_bar.showMessage(
                    f"Selected: {path.name}  |  Transcript: {sibling.name}"
                )
            else:
                self._status_bar.showMessage(f"Selected: {path.name} (transcript failed to load)")
        else:
            self._status_bar.showMessage(f"Selected: {path.name} (no matching transcript)")

    def _on_import(self) -> None:
        """Import a .covey or .txt transcript and its matching audio, if any.

        A .txt transcript is parsed into memory, written (or overwritten) to
        its .covey sibling, and the .covey path is used from then on.  The
        already-parsed result is handed to the loader so the freshly written
        .covey file does not need to be read back.
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Transcript",
            str(self._current_folder()),
            "Covey Transcripts (*.covey);;Text Transcripts (*.txt)",
        )
        if not file_path:
            return

        path = Path(file_path)
        if self._paths_equal(path, self._transcription_path):
            return  # already open

        # Same stem and folder, so this applies to both .txt and .covey.
        audio_sibling = find_sibling(path, AUDIO_EXTENSIONS)

        result: TranscriptionResult | None = None
        transcription_path = path
        if path.suffix.lower() == ".txt":
            # Parse first so a broken file doesn't disturb the current session.
            result = self._parse_transcription(path)
            if result is None:
                return

            if audio_sibling is not None:
                result.audio_file = str(audio_sibling)

            written = self._write_covey_for_txt(path, result)
            if written is None:
                target = path.with_suffix(f".{JsonFormatter().file_extension()}")
                self._status_bar.showMessage(f"Import failed: could not write {target.name}")
                return
            transcription_path = written

        # Reuse the in-memory result if we have one; otherwise parse the file.
        loaded = self._load_transcription(transcription_path, result)
        if loaded is None:
            self._status_bar.showMessage(f"Import failed: could not load {transcription_path.name}")
            return

        # Close the current audio (if any), then open the matching audio file.
        self._close_audio()
        if audio_sibling is not None:
            self._open_audio(audio_sibling)

        message = f"Imported {len(loaded.segments)} segment(s) from {path.name}"
        if audio_sibling is not None:
            message += f"  |  Audio: {audio_sibling.name}"
        else:
            message += "  (no matching audio file)"
        if path.suffix.lower() == ".txt":
            message += f"  |  Saved to {transcription_path.name}"
        self._status_bar.showMessage(message)

    def _load_transcription(
        self,
        path: Path,
        result: TranscriptionResult | None = None
    ) -> TranscriptionResult | None:
        """Make the transcript at *path* the current one and display it.

        *result* may be supplied when the file contents were already parsed
        (e.g. a .txt import that just wrote its .covey sibling); otherwise
        *path* is parsed.  Returns the result on success and ``None`` on
        failure, leaving the current session untouched.
        """
        if result is None:
            result = self._parse_transcription(path)
            if result is None:
                return None

        self._apply_transcription(path, result)
        return result

    def _parse_transcription(self, path: Path) -> TranscriptionResult | None:
        """Read and parse *path* without modifying the current session.
        """
        suffix = path.suffix.lower()
        parsers = {
            ".covey": JsonFormatter.parse,
            ".txt": parse_transcript_txt,
        }
        parser = parsers.get(suffix)
        if parser is None:
            self._status_bar.showMessage(f"Import failed: unsupported file type '{path.suffix}'")
            return None

        try:
            text = path.read_text(encoding="utf-8-sig")
            result = parser(text)
        except Exception as exc:
            self._status_bar.showMessage(f"Import failed: {self._concise_error(exc)}")
            return None

        if not result.segments:
            self._status_bar.showMessage(f"Import failed: no transcript entries found")
            return None

        return result

    def _write_covey_for_txt(self, path: Path, result: TranscriptionResult) -> Path | None:
        """Write *result* to the .covey sibling of an imported .txt transcript.

        The file is created when missing and overwritten when present, so the
        .covey on disk always reflects the imported transcript.  Returns the
        written path, or ``None`` when the write fails.
        """
        target = path.with_suffix(f".{JsonFormatter().file_extension()}")
        try:
            target.write_text(JsonFormatter().format(result), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not write %s: %s", target, exc)
            return None

        logger.info("Wrote %s from %s", target, path)
        return target

    def _apply_transcription(self, path: Path, result: TranscriptionResult) -> None:
        """Make *result* the current transcript and show it in the view."""
        self._stop_playback()
        self._transcription = result
        self._transcription_path = str(path)
        self._transcript_view.load_result(result)
        self._update_action_states()
        self._refresh_speaker_combo()

    @staticmethod
    def _concise_error(exc: Exception) -> str:
        """One-line, bounded description of an import error for the status bar."""
        message = " ".join(str(exc).splitlines()).strip() or exc.__class__.__name__
        if len(message) > 120:
            message = f"{message[:117]}..."
        return message

    def _close_transcription(self) -> None:
        """Discard the currently loaded transcription, if any."""
        self._stop_playback()
        self._transcription = None
        self._transcription_path = None
        self._transcript_view.clear()
        self._update_action_states()
        if self._speaker_label is not None:
            self._speaker_label.setVisible(False)
        if self._speaker_combo is not None:
            self._speaker_combo.setVisible(False)

    def _open_audio(self, path: Path) -> None:
        """Open *path* as the current audio file."""
        self._stop_playback()
        self._audio_path = str(path)
        self._file_name_label.setText(path.name)
        self._file_name_label.setToolTip(str(path))
        self._file_name_label.setVisible(True)
        self._audio_player.set_source(str(path))
        self._update_action_states()

    def _close_audio(self) -> None:
        """Discard the currently opened audio file, if any."""
        self._stop_playback()
        self._audio_path = None
        self._file_name_label.setVisible(False)
        self._update_action_states()

    def _update_action_states(self) -> None:
        """Re-evaluate the toolbar and File-menu action enabled states.

        Centralizes the enable/disable logic so the actions compose correctly
        across playback, pipeline, and summarization state instead of one
        concern overwriting another. While the summarize dialog is open
        (``self._summarize_dialog``) the actions that must not run concurrently
        with it stay disabled: Start, File/Open, File/Import, and
        File/Summarize.
        """
        playing = self._playing
        processing = self._worker_thread is not None and self._worker_thread.isRunning()
        has_result = self._transcription is not None
        locked = self._summarize_dialog is not None  # True while the summarize dialog is open
        busy = playing or processing or locked

        logger.debug(
            "Updating action states: playing=%s, processing=%s, locked=%s, has_result=%s, busy=%s",
            self._playing,
            processing,
            locked,
            has_result,
            busy,
        )

        self._start_btn.setEnabled(self._audio_path is not None and not busy)
        self._stop_btn.setEnabled(playing or processing)

        self._open_action.setEnabled(not playing and not locked)
        self._import_action.setEnabled(not playing and not locked)
        self._summarize_action.setEnabled(has_result and not processing and not locked)

    def _set_playback_state(self, playing: bool) -> None:
        """Lock non-playback actions while audio is active and restore them afterwards."""
        self._playing = playing
        self._update_action_states()

    def _stop_playback(self) -> None:
        """Stop any active audio playback and clear its UI state."""
        if self._playing:
            self._audio_player.stop()
            self._playing = False
        self._playback_poll_timer.stop()
        self._highlighted_row = None
        self._transcript_view.highlight_row(None)
        self._set_playback_state(False)

    @staticmethod
    def _paths_equal(a: str | Path | None, b: str | Path | None) -> bool:
        """Compare two file paths, resolving symlinks and relative paths."""
        if a is None or b is None:
            return False
        return Path(a).resolve() == Path(b).resolve()

    def _current_folder(self) -> Path:
        """Folder of the currently opened audio or transcription file.

        Falls back to the home directory when no file is open yet.
        """
        for path in (self._audio_path, self._transcription_path):
            if path:
                return Path(path).parent
        return Path.home()

    def _default_transcription_path(self) -> Path | None:
        """Path of the default transcription file for the open audio.

        The file shares the recording's name (stem) and folder, using the
        ``.covey`` JSON extension. Returns ``None`` when no audio is open.
        """
        if not self._audio_path:
            return None
        return Path(self._audio_path).with_suffix(f".{JsonFormatter().file_extension()}")

    def _transcription_save_path(self) -> Path | None:
        """Path the current result is synchronized to.

        A loaded transcription file is the source of truth, so edits are
        written back to it. Only when no transcription is loaded (a fresh
        transcription) does this fall back to the default ``.covey`` sibling
        of the open audio.
        """
        if self._transcription_path:
            return Path(self._transcription_path)
        return self._default_transcription_path()

    def _save_transcription(self) -> Path | None:
        """Synchronize the current result to its transcription file.

        Writes to the loaded ``.covey`` file when one is open (so speaker
        renames and finished transcriptions stay in sync with the file the
        user is working on), otherwise to the default file next to the
        recording. Returns the written path, or ``None`` when there is
        nothing to save or the write fails.
        """
        if self._transcription is None:
            return None
        path = self._transcription_save_path()
        if path is None:
            return None
        try:
            path.write_text(JsonFormatter().format(self._transcription), encoding="utf-8")
        except OSError as e:
            QMessageBox.critical(self, "Save Error", f"Could not save transcription: {e}")
            return None
        self._transcription_path = str(path)
        logger.info("Saved transcription to %s", path)
        return path

    # ------------------------------------------------------------------
    # Slots — pipeline
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        if not self._audio_path:
            QMessageBox.warning(self, "No File", "Please select an audio file first.")
            return

        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        # Stop audio playback if active
        if self._playing:
            self._audio_player.stop()
            self._playing = False

        self._transcript_view.clear()
        # Hide speaker filter during processing
        if self._speaker_label:
            self._speaker_label.setVisible(False)
        if self._speaker_combo:
            self._speaker_combo.setVisible(False)
        self._progress_panel.setVisible(True)
        self._progress_panel.set_progress(0, 100)
        self._progress_panel.start_timer()
        self._current_stage = ""
        self._diarization_skipped = False

        # Create signals and worker
        signals = PipelineSignals()
        self._worker = PipelineWorker(
            audio_file=self._audio_path,
            settings=self.settings,
            signals=signals,
        )

        # Wire signals
        signals.stage_changed.connect(self._on_stage_changed)
        signals.progress.connect(self._on_progress)
        signals.model_loaded.connect(self._on_model_loaded)
        signals.result_ready.connect(self._on_result_ready)
        signals.error.connect(self._on_error)
        signals.diarization_skipped.connect(self._on_diarization_skipped)
        signals.finished.connect(self._on_worker_finished)
        signals.cancelled.connect(self._on_worker_cancelled)

        # Start thread
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker_thread.start()

        self._update_action_states()
        self._status_bar.showMessage("Processing...")

    def _on_stop(self) -> None:
        """Stop the active audio playback, or cancel the running pipeline."""
        # Stop audio playback if active
        if self._playing:
            self._playing = False
            self._audio_player.stop()
            self._playback_poll_timer.stop()
            self._highlighted_row = None
            self._transcript_view.highlight_row(None)
            self._set_playback_state(False)
            self._status_bar.showMessage("Playback stopped")
            return

        # Otherwise, cancel the running pipeline
        if self._worker is not None:
            self._worker.cancel()
        self._set_playback_state(False)
        self._status_bar.showMessage("Stopping...")

    def _on_stage_changed(self, stage: str) -> None:
        """Show the current pipeline stage in the status bar."""
        self._current_stage = stage
        self._status_bar.showMessage(stage)

    def _on_model_loaded(self, model_size: str, device: str, fallback_reason: str = "") -> None:
        """Update status-bar badges with the resolved model and device.

        ``fallback_reason`` explains any model/device change (e.g. a CPU
        downgrade or a GPU→CPU fallback) and is used as the tooltip for both
        badges.
        """
        self._update_badges(model_size, device, fallback_reason)

    def _on_progress(self, current: int, total: int) -> None:
        """Update the progress bar and mirror the progress in the status bar."""
        self._progress_panel.set_progress(current, total)
        pct = round(current / total * 100) if total else 0
        label = (self._current_stage or "Processing").rstrip(".")
        self._status_bar.showMessage(f"{label} — {pct}%")

    def _on_result_ready(self, result: TranscriptionResult) -> None:
        self._transcription = result
        self._transcript_view.load_result(result)
        speakeers_info = f"{result.num_speakers or 0} speakers, " if result.num_speakers else ""
        note = " (no speaker labels)" if self._diarization_skipped else ""
        saved = self._save_transcription()
        saved_note = f"  |  Saved to {saved.name}" if saved is not None else ""
        self._status_bar.showMessage(
            f"Done — {speakeers_info}{len(result.segments)} segments, "
            f"language: {result.language}{note}{saved_note}"
        )
        # Show speaker filter combo only for diarized transcripts
        self._refresh_speaker_combo()

    def _on_error(self, message: str) -> None:
        QMessageBox.critical(self, "Error", message)
        self._progress_panel.reset()
        self._status_bar.showMessage("Error — see details above")

    def _on_diarization_skipped(self) -> None:
        """Note that diarization was skipped; surfaced in the final status message."""
        self._diarization_skipped = True

    def _on_worker_finished(self) -> None:
        self._progress_panel.reset()
        if self._worker_thread is not None:
            self._worker_thread.quit()
            self._worker_thread.wait()
            self._worker_thread = None
            self._worker = None
        self._update_action_states()

    def _on_worker_cancelled(self) -> None:
        self._status_bar.showMessage("Cancelled")

    # ------------------------------------------------------------------
    # Slots — interaction
    # ------------------------------------------------------------------

    def _on_segment_clicked(self, index: int) -> None:
        """Play audio from the clicked segment's timestamp."""
        if not self._audio_path:
            return
        seg = self._transcript_view.get_segment(index)
        if seg is None:
            return
        self._transcript_view.highlight_row(index)
        self._transcript_view.scroll_to_row(index)
        self._audio_player.play_from(seg.start)
        self._highlighted_row = index
        self._playback_poll_timer.start()
        self._set_playback_state(True)
        self._status_bar.showMessage(
            f"Playing from {self._format_seconds(seg.start)} — {seg.text[:60]}..."
        )

    def _on_playback_finished(self) -> None:
        """Called when audio playback reaches the end naturally."""
        self._playing = False
        self._playback_poll_timer.stop()
        self._highlighted_row = None
        self._transcript_view.highlight_row(None)
        self._set_playback_state(False)
        self._status_bar.showMessage("Playback finished")

    def _on_speaker_clicked(self, index: int) -> None:
        """Open rename dialog for the clicked speaker."""
        # TODO: should define macro states for the app and util funcs to check
        if self._summarize_dialog is not None:
            self._status_bar.showMessage("Cannot rename speakers while summarizing")
            return  # don't allow renaming while summarizing

        seg = self._transcript_view.get_segment(index)
        if seg is None:
            return

        # Collect other distinct speaker names (excluding the clicked one)
        other_speakers = {
            s.speaker
            for s in self._transcription.segments
            if s.speaker and s.speaker != seg.speaker
        }

        dialog = RenameSpeakerDialog(seg.speaker, other_speakers, self)
        if dialog.exec():
            new_name = dialog.speaker_name()
            if not new_name:
                return
            scope = dialog.scope()
            renamed = 0
            if scope == "all":
                old_name = seg.speaker
                for s in self._transcription.segments:
                    if s.speaker == old_name:
                        s.speaker = new_name
                        renamed += 1
            else:
                seg.speaker = new_name
                renamed = 1
            self._transcript_view.refresh()
            self._refresh_speaker_combo()

            # Keep the loaded .covey file in sync with the renamed result.
            saved = self._save_transcription()
            message = f"Renamed {renamed} segment(s) to {new_name}"
            if saved is not None:
                message += f"  |  Saved to {saved.name}"
            self._status_bar.showMessage(message)

    def _on_speaker_filter_changed(self, text: str) -> None:
        """Filter transcript view to show only the selected speaker."""
        if text == "All":
            self._transcript_view.filter_by_speaker(None)
        else:
            self._transcript_view.filter_by_speaker(text)

    def _poll_playback_position(self) -> None:
        """Track playback position: highlight the active segment, keep it in
        view, and mirror the segment being heard in the status bar."""
        pos_ms = self._audio_player.position_ms()
        pos_sec = pos_ms / 1000.0
        # Start the search at the currently highlighted row — playback moves
        # forward, so the next segment is almost always at or after it.
        row = self._transcript_view.find_segment_at(pos_sec, start_row=self._highlighted_row)
        if row is None or row == self._highlighted_row:
            return
        self._transcript_view.highlight_row(row)
        self._transcript_view.scroll_to_row(row)
        self._highlighted_row = row
        seg = self._transcript_view.get_segment(row)
        if seg is not None:
            self._status_bar.showMessage(self._segment_status_text(seg))

    # ------------------------------------------------------------------
    # Slots — summarization
    # ------------------------------------------------------------------

    def _on_summarize(self) -> None:
        """Open the summarize dialog for the current transcription.

        The dialog is free-floating (non-modal) so the main window stays
        usable, but the actions that must not run while summarizing — Start
        and Open/Import/Summarize — are disabled until it closes.
        """
        if self._transcription is None:
            return

        # Reuse the already-open dialog instead of stacking duplicates.
        if self._summarize_dialog is not None:
            self._summarize_dialog.raise_()
            self._summarize_dialog.activateWindow()
            return

        transcript = TxtFormatter().format(self._transcription)
        # Summary files are named after the audio (or transcript) file.
        base_path = self._audio_path or self._transcription_path
        dialog = SummarizeDialog(self.settings, transcript, self, base_path=base_path)
        dialog.finished.connect(self._on_summarize_dialog_finished)
        self._summarize_dialog = dialog
        self._update_action_states()
        dialog.show()

    def _on_summarize_dialog_finished(self, _result: int) -> None:
        """Drop the dialog reference once it closes and release the action lock."""
        dialog = self._summarize_dialog
        self._summarize_dialog = None
        self._update_action_states()
        if dialog is not None:
            dialog.deleteLater()

    # ------------------------------------------------------------------
    # Slots — settings / about
    # ------------------------------------------------------------------

    def _on_settings(self) -> None:
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec():
            self._update_badges(self.settings.model_size, self.settings.device)
            self._status_bar.showMessage("Settings updated")

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About Covey",
            f"<h3>Covey v{__version__}</h3>"
            "<p>A desktop app for transcribing meeting recordings and identifying speakers.</p>"
            "<p>Powered by <b>faster-whisper</b> and <b>pyannote.audio</b>.</p>"
            "<p>All processing is local and offline.</p>",
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_badges(self, model_size: str, device: str, fallback_reason: str = "") -> None:
        """Update the status-bar badges (model / device) and their tooltips.

        When *fallback_reason* explains a model/device change (CPU downgrade,
        GPU→CPU fallback) it becomes the tooltip for both badges; otherwise
        descriptive defaults are used.
        """
        self._model_label.setText(f"whisper {model_size}")
        self._device_label.setText(device)
        if fallback_reason:
            self._model_label.setToolTip(fallback_reason)
            self._device_label.setToolTip(fallback_reason)
        else:
            self._model_label.setToolTip(f"Whisper model: {model_size}")
            self._device_label.setToolTip(f"Compute device: {device}")

    @staticmethod
    def _format_seconds(seconds: float) -> str:
        """Quick timestamp formatting for the status bar (HH:MM:SS)."""
        return format_timestamp(seconds)

    @staticmethod
    def _segment_status_text(seg: SegmentData) -> str:
        """Short status-bar description of a segment: 'HH:MM:SS [Speaker] — text'."""
        ts = format_timestamp(seg.start)
        speaker = f" [{seg.speaker}]" if seg.speaker else ""
        prefix = f"{ts}{speaker} — "
        max_text = max(1, 99 - len(prefix) - 3)
        text = seg.text
        if len(text) > max_text:
            text = text[:max_text] + "..."
        return f"{prefix}{text}"

    def _refresh_speaker_combo(self) -> None:
        """Rebuild the speaker combo box from the current result's segments."""
        if self._speaker_combo is None or self._speaker_label is None:
            return

        result = self._transcription
        has_diarization = (
            result is not None and result.segments and any(s.speaker for s in result.segments)
        )

        if not has_diarization:
            self._speaker_label.setVisible(False)
            self._speaker_combo.setVisible(False)
            return

        # Collect distinct speaker names
        speakers = sorted({s.speaker for s in result.segments if s.speaker})

        self._speaker_combo.blockSignals(True)
        current = self._speaker_combo.currentText()
        self._speaker_combo.clear()
        self._speaker_combo.addItem("All")
        for sp in speakers:
            self._speaker_combo.addItem(sp)
        # Restore previous selection if it still exists
        if current in speakers or current == "All":
            self._speaker_combo.setCurrentText(current)
        else:
            self._speaker_combo.setCurrentText("All")
        self._speaker_combo.blockSignals(False)

        self._speaker_label.setVisible(True)
        self._speaker_combo.setVisible(True)
