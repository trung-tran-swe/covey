"""Custom widgets for the covey GUI."""

from __future__ import annotations

import subprocess

from PySide6.QtCore import QEvent, QElapsedTimer, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QWidget,
)

from covey.core.dataclasses import SegmentData, TranscriptionResult
from covey.core.timestamps import format_timestamp


class TranscriptView(QScrollArea):
    """Scrollable widget for displaying and interacting with transcript segments.

    Uses a QGridLayout — each segment is a row with fixed columns for
    timestamp, speaker, colon, and expanding text.  Emits signals when
    the user clicks a timestamp (play audio) or speaker label (rename).
    """

    segment_clicked = Signal(int)  # segment index
    speaker_clicked = Signal(int)  # segment index

    # Column indices
    COL_TS = 0
    COL_SPEAKER = 1
    COL_COLON = 2
    COL_TEXT = 3

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)

        self._container = QWidget()
        self._grid = QGridLayout(self._container)
        self._grid.setAlignment(Qt.AlignTop)
        self._grid.setSpacing(6)
        self._grid.setContentsMargins(4, 4, 4, 4)
        self._grid.setColumnStretch(self.COL_TEXT, 1)
        self.setWidget(self._container)

        self._segments: list[SegmentData] = []
        self._row_widgets: dict[int, dict[int, QWidget]] = {}
        self._widget_to_row: dict[int, int] = {}  # id(widget) → row
        self._hovered_row: int | None = None
        self._playing_row: int | None = None

        # Placeholder label (shown when no transcript loaded)
        self._placeholder: QLabel | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_result(self, result: TranscriptionResult) -> None:
        """Populate the view with transcript segments."""
        self.clear()
        self._all_segments = result.segments
        self._segments = list(self._all_segments)

        if not self._segments:
            self._placeholder = QLabel("No speech detected.")
            self._placeholder.setObjectName("placeholderLabel")
            self._placeholder.setAlignment(Qt.AlignCenter)
            self._grid.addWidget(self._placeholder, 0, 0, 1, 4)
            return

        for row, seg in enumerate(self._segments):
            self._add_segment_row(row, seg)

    def filter_by_speaker(self, speaker: str | None) -> None:
        """Show only segments for the given speaker, or all if *speaker* is None."""
        if not hasattr(self, '_all_segments') or not self._all_segments:
            return
        if speaker is None:
            filtered = list(self._all_segments)
        else:
            filtered = [s for s in self._all_segments if s.speaker == speaker]
        self.clear()
        self._segments = filtered
        if not self._segments:
            self._placeholder = QLabel("No segments for this speaker.")
            self._placeholder.setObjectName("placeholderLabel")
            self._placeholder.setAlignment(Qt.AlignCenter)
            self._grid.addWidget(self._placeholder, 0, 0, 1, 4)
            return
        for row, seg in enumerate(self._segments):
            self._add_segment_row(row, seg)

    def get_segment(self, index: int) -> SegmentData | None:
        """Return the segment at the given display row (respects active filter)."""
        if 0 <= index < len(self._segments):
            return self._segments[index]
        return None

    def find_segment_at(self, seconds: float, start_row: int | None = None) -> int | None:
        """Return the display-row index of the segment currently being heard.

        Segments are ordered by start time — as produced by the transcription
        pipeline and all import parsers.  The current segment is the one with
        the latest start time not after *seconds* (ties resolve to the last
        such row).  This stays correct even when segments are separated by
        gaps (silence), or when a segment's end time is missing or degenerate
        (e.g. text-format imports record only a start time, so ``end == start``).

        *start_row* hints where to begin searching — normally the row that is
        currently highlighted.  Since playback advances forward, the search
        starts at the hint and stops at the first segment that starts after
        *seconds*, avoiding a full rescan on every poll.  Segments before the
        hint are still checked when the position lies behind it (e.g. the user
        clicked an earlier segment).
        """
        segments = self._segments
        if not segments:
            return None

        if start_row is None:
            start_row = 0
        else:
            start_row = max(0, min(start_row, len(segments) - 1))

        # Forward pass — the normal playback direction.  The last segment
        # whose start is not after *seconds* is the current one; starts
        # ascend, so scanning can stop at the first segment that starts later.
        best: int | None = None
        for i in range(start_row, len(segments)):
            if segments[i].start <= seconds:
                best = i
            else:
                break
        if best is not None:
            return best

        # The position is behind the hint (e.g. a backward jump): the current
        # segment lies before start_row.
        for i in range(start_row - 1, -1, -1):
            if segments[i].start <= seconds:
                return i
        return None

    def highlight_row(self, row: int | None) -> None:
        """Highlight *row* as the currently-playing segment (or clear if None)."""
        # Clear previous playing highlight
        if self._playing_row is not None and self._playing_row != row:
            self._apply_playing_highlight(self._playing_row, False)
        self._playing_row = row
        if row is not None:
            self._apply_playing_highlight(row, True)

    def scroll_to_row(self, row: int) -> None:
        """Scroll the view to make *row* visible."""
        w = self._row_widgets.get(row, {}).get(self.COL_TEXT)
        if w is not None:
            self.ensureWidgetVisible(w, 0, 20)

    def refresh(self) -> None:
        """Re-render all segments (after speaker rename, etc.)."""
        for row, seg in enumerate(self._segments):
            self._update_speaker_cell(row, seg)

    def clear(self) -> None:
        """Remove all segment widgets from the grid."""
        if self._placeholder:
            self._placeholder.deleteLater()
            self._placeholder = None
        for row_widgets in self._row_widgets.values():
            for w in row_widgets.values():
                w.deleteLater()
        self._row_widgets.clear()
        self._widget_to_row.clear()
        self._hovered_row = None
        self._playing_row = None
        self._segments = []

    # ------------------------------------------------------------------
    # Hover highlighting
    # ------------------------------------------------------------------

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """Track enter/leave to highlight the entire row under the cursor,
        and forward clicks on the text label to ``segment_clicked``."""
        if event.type() == QEvent.Enter:
            row = self._widget_to_row.get(id(obj))
            if row is not None and row != self._hovered_row:
                # Clear the previously hovered row (if any)
                if self._hovered_row is not None:
                    self._apply_row_highlight(self._hovered_row, False)
                self._hovered_row = row
                self._apply_row_highlight(row, True)
        elif event.type() == QEvent.Leave:
            row = self._widget_to_row.get(id(obj))
            if row is not None and row == self._hovered_row:
                self._hovered_row = None
                self._apply_row_highlight(row, False)
        elif event.type() == QEvent.MouseButtonPress:
            row = self._widget_to_row.get(id(obj))
            if row is not None:
                row_widgets = self._row_widgets.get(row, {})
                if row_widgets.get(self.COL_TEXT) is obj:
                    self.segment_clicked.emit(row)
        return super().eventFilter(obj, event)

    def _apply_row_highlight(self, row: int, on: bool) -> None:
        """Set or clear the hover highlight on the text cell only."""
        w = self._row_widgets.get(row, {}).get(self.COL_TEXT)
        if w is None:
            return
        w.setProperty("rowHovered", on)
        self._repolish(w)

    def _apply_playing_highlight(self, row: int, on: bool) -> None:
        """Set or clear the playing highlight on the entire row."""
        for col in (self.COL_TS, self.COL_SPEAKER, self.COL_COLON, self.COL_TEXT):
            w = self._row_widgets.get(row, {}).get(col)
            if w is None:
                continue
            w.setProperty("playing", on)
            self._repolish(w)

    @staticmethod
    def _repolish(w: QWidget) -> None:
        """Re-apply the stylesheet after a dynamic property change."""
        style = w.style()
        if style is not None:
            style.unpolish(w)
            style.polish(w)
        w.update()

    # ------------------------------------------------------------------
    # Row building
    # ------------------------------------------------------------------

    def _add_segment_row(self, row: int, seg: SegmentData) -> None:
        """Insert a full segment row into the grid."""
        widgets: dict[int, QWidget] = {}

        # Timestamp
        ts_btn = QPushButton(format_timestamp(seg.start))
        ts_btn.setObjectName("tsButton")
        ts_btn.setFlat(True)
        ts_btn.setCursor(Qt.PointingHandCursor)
        ts_btn.clicked.connect(lambda checked=False, r=row: self.segment_clicked.emit(r))
        self._grid.addWidget(ts_btn, row, self.COL_TS, Qt.AlignTop)
        widgets[self.COL_TS] = ts_btn

        # Speaker + colon (or placeholder)
        if seg.speaker:
            speaker_btn = QPushButton(seg.speaker)
            speaker_btn.setObjectName("speakerButton")
            speaker_btn.setFlat(True)
            speaker_btn.setCursor(Qt.PointingHandCursor)
            speaker_btn.clicked.connect(
                lambda checked=False, r=row: self.speaker_clicked.emit(r)
            )
            self._grid.addWidget(speaker_btn, row, self.COL_SPEAKER, Qt.AlignTop)
            widgets[self.COL_SPEAKER] = speaker_btn

            colon = QLabel(":")
            colon.setObjectName("colonLabel")
            self._grid.addWidget(colon, row, self.COL_COLON, Qt.AlignTop)
            widgets[self.COL_COLON] = colon

        # Text — selectable, expands to fill remaining width
        text_label = QLabel(seg.text)
        text_label.setObjectName("textLabel")
        text_label.setWordWrap(True)
        text_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._grid.addWidget(text_label, row, self.COL_TEXT, Qt.AlignTop)
        widgets[self.COL_TEXT] = text_label

        self._row_widgets[row] = widgets

        # Register for hover tracking
        for w in widgets.values():
            self._widget_to_row[id(w)] = row
            w.setAttribute(Qt.WA_Hover, True)
            w.installEventFilter(self)

    def _update_speaker_cell(self, row: int, seg: SegmentData) -> None:
        """Replace the speaker cell after a rename."""
        old = self._row_widgets.get(row, {})
        old_speaker = old.get(self.COL_SPEAKER)
        old_colon = old.get(self.COL_COLON)

        if seg.speaker:
            if old_speaker is not None:
                # Just update the text
                old_speaker.setText(seg.speaker)
                return
            # Segment gained a speaker — insert speaker + colon
            speaker_btn = QPushButton(seg.speaker)
            speaker_btn.setObjectName("speakerButton")
            speaker_btn.setFlat(True)
            speaker_btn.setCursor(Qt.PointingHandCursor)
            speaker_btn.clicked.connect(
                lambda checked=False, r=row: self.speaker_clicked.emit(r)
            )
            self._grid.addWidget(speaker_btn, row, self.COL_SPEAKER, Qt.AlignTop)
            old[self.COL_SPEAKER] = speaker_btn

            colon = QLabel(":")
            colon.setObjectName("colonLabel")
            self._grid.addWidget(colon, row, self.COL_COLON, Qt.AlignTop)
            old[self.COL_COLON] = colon

            # Register new widgets for hover tracking
            for w in (speaker_btn, colon):
                self._widget_to_row[id(w)] = row
                w.setAttribute(Qt.WA_Hover, True)
                w.installEventFilter(self)
        else:
            # Speaker removed
            if old_speaker is not None:
                self._widget_to_row.pop(id(old_speaker), None)
                old_speaker.deleteLater()
                del old[self.COL_SPEAKER]
            if old_colon is not None:
                self._widget_to_row.pop(id(old_colon), None)
                old_colon.deleteLater()
                del old[self.COL_COLON]


class ProgressPanel(QWidget):
    """Progress bar and elapsed-time counter."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)  # indeterminate by default
        layout.addWidget(self._progress, 1)

        self._elapsed_label = QLabel("00:00")
        self._elapsed_label.setObjectName("elapsedLabel")
        layout.addWidget(self._elapsed_label)

        self._elapsed_seconds = 0
        self._timer = None

        self.setVisible(False)

    def start_timer(self) -> None:
        """Begin counting elapsed time."""
        self._elapsed_seconds = 0
        self._elapsed_label.setText("00:00")
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)

    def stop_timer(self) -> None:
        """Stop the elapsed-time counter."""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        self._elapsed_seconds += 1
        m, s = divmod(self._elapsed_seconds, 60)
        self._elapsed_label.setText(f"{m:02d}:{s:02d}")

    def set_progress(self, current: int, total: int) -> None:
        """Update progress bar to determinate mode."""
        self._progress.setRange(0, total)
        self._progress.setValue(current)

    def set_indeterminate(self) -> None:
        """Set progress bar to indeterminate (busy) mode."""
        self._progress.setRange(0, 0)

    def reset(self) -> None:
        """Stop timer, reset display, and hide."""
        self.stop_timer()
        self._progress.setRange(0, 0)
        self._elapsed_label.setText("00:00")
        self.setVisible(False)


class AudioPlayer(QObject):
    """Manages audio playback with QMediaPlayer and ffplay fallback.

    Emits ``playback_finished`` when audio reaches the end naturally
    (not on manual stop).
    """

    playback_finished = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._player: QMediaPlayer | None = None
        self._audio_output: QAudioOutput | None = None
        self._audio_file: str | None = None
        self._use_ffplay = False
        self._ffplay_poll_timer: QTimer | None = None
        self._start_offset_ms: int = 0
        self._elapsed: QElapsedTimer = QElapsedTimer()

    def set_source(self, audio_file: str) -> None:
        """Set the audio source file."""
        self._audio_file = audio_file
        self._use_ffplay = False

        try:
            self._player = QMediaPlayer()
            self._audio_output = QAudioOutput()
            self._player.setAudioOutput(self._audio_output)
            self._player.setSource(QUrl.fromLocalFile(audio_file))
            # Connect end-of-media signal
            self._player.mediaStatusChanged.connect(self._on_media_status)
        except Exception:
            # QMediaPlayer not available — fall back to ffplay
            self._use_ffplay = True
            self._player = None
            self._audio_output = None

    def play_from(self, seconds: float) -> None:
        """Seek to position and start playback."""
        self._start_offset_ms = int(seconds * 1000)
        self._elapsed.start()
        if self._use_ffplay:
            self._play_via_ffplay(seconds)
        elif self._player is not None:
            self._player.setPosition(self._start_offset_ms)
            self._player.play()

    def position_ms(self) -> int:
        """Return the current playback position in milliseconds."""
        if self._use_ffplay:
            return self._start_offset_ms + self._elapsed.elapsed()
        if self._player is not None:
            return self._player.position()
        return 0

    def stop(self) -> None:
        """Stop playback."""
        self._stop_ffplay_poll()
        if self._use_ffplay:
            self._ffplay_proc = getattr(self, "_ffplay_proc", None)
            if self._ffplay_proc is not None:
                self._ffplay_proc.terminate()
                self._ffplay_proc = None
        elif self._player is not None:
            self._player.stop()

    def _on_media_status(self, status: QMediaPlayer.MediaStatus) -> None:
        """Handle QMediaPlayer media status changes."""
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.playback_finished.emit()

    def _play_via_ffplay(self, seconds: float) -> None:
        """Play audio using ffplay as a subprocess fallback."""
        if not self._audio_file:
            return
        # Kill any existing ffplay process
        existing = getattr(self, "_ffplay_proc", None)
        if existing is not None:
            existing.terminate()
        self._stop_ffplay_poll()
        try:
            self._ffplay_proc = subprocess.Popen(
                [
                    "ffplay",
                    "-nodisp",
                    "-autoexit",
                    "-ss",
                    str(seconds),
                    str(self._audio_file),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return  # ffplay not available — silently fail

        # Poll the subprocess; emit finished when it exits
        self._ffplay_poll_timer = QTimer(self)
        self._ffplay_poll_timer.timeout.connect(self._poll_ffplay)
        self._ffplay_poll_timer.start(250)  # check every 250ms

    def _poll_ffplay(self) -> None:
        """Check if the ffplay subprocess has exited."""
        proc = getattr(self, "_ffplay_proc", None)
        if proc is None:
            self._stop_ffplay_poll()
            return
        if proc.poll() is not None:
            self._ffplay_proc = None
            self._stop_ffplay_poll()
            self.playback_finished.emit()

    def _stop_ffplay_poll(self) -> None:
        """Stop the ffplay polling timer."""
        if self._ffplay_poll_timer is not None:
            self._ffplay_poll_timer.stop()
            self._ffplay_poll_timer = None
