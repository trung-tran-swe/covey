"""Pipeline orchestrator — runs audio→transcription→diarization→alignment on a QThread."""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from covey.config.settings import Settings
from covey.core.alignment import align_segments
from covey.core.audio import AudioLoader
from covey.core.dataclasses import TranscriptionResult
from covey.core.diarization import Diarizer
from covey.core.transcriber import Transcriber
from covey.utils.exceptions import CoveyError
from covey.utils.ffmpeg import check_ffmpeg

logger = logging.getLogger(__name__)


class PipelineStage(str, Enum):
    """Human-readable labels for each pipeline stage."""

    LOADING = "Loading audio..."
    TRANSCRIBING = "Transcribing..."
    DIARIZING = "Identifying speakers..."
    ALIGNING = "Aligning speakers..."
    DONE = "Done"


class PipelineSignals(QObject):
    """Signals emitted by PipelineWorker during execution.

    These are created on the GUI thread and connected to GUI slots.
    Qt's auto-connection ensures cross-thread signals are queued.
    """

    stage_changed = Signal(str)  # PipelineStage value (human label)
    progress = Signal(int, int)  # current, total
    model_download_progress = Signal(int)  # 0-100 (reserved for future use)
    model_loaded = Signal(str, str, str)  # model_size, device, fallback_reason ("")
    result_ready = Signal(TranscriptionResult)
    error = Signal(str)  # user-facing error message
    diarization_skipped = Signal()
    finished = Signal()  # emitted on both success and error
    cancelled = Signal()


class PipelineWorker(QObject):
    """Runs the full transcription pipeline on a background thread.

    Usage:
        worker = PipelineWorker(audio_file, settings, signals)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        thread.start()

    Call cancel() to request cooperative cancellation (checked between stages).
    """

    def __init__(
            self,
            audio_file: str,
            settings: Settings,
            signals: PipelineSignals,
    ):
        super().__init__()
        self.audio_file = audio_file
        self.settings = settings
        self.signals = signals
        self._cancelled = False

    def cancel(self) -> None:
        """Request cancellation. The worker checks this between stages."""
        self._cancelled = True
        logger.info("Cancellation requested for pipeline worker")

    @Slot()  # type: ignore[untyped-decorator]
    def run(self) -> None:
        """Execute the full pipeline. Emits signals at each stage.

        Progress ranges (0–100%):
            Loading:        0% → 10%
            Transcribing:  10% → 70% (fine-grained, per segment timestamp)
            Diarizing:     70% → 85% (coarse — no streaming API available)
            Aligning:      85% → 95%
            Finalize:      95% → 100%

        When diarization is skipped the transcription range expands to 10% → 95%.
        """
        try:
            has_diarization = bool(self.settings.hf_token)

            # Stage 1: Load audio ──────────────────────────────────────
            self.signals.stage_changed.emit(PipelineStage.LOADING.value)
            self.signals.progress.emit(0, 100)
            check_ffmpeg()

            if self._cancelled:
                self.signals.cancelled.emit()
                return

            loader = AudioLoader(self.audio_file, self.settings.sample_rate)
            audio, sample_rate = loader.load()
            duration = audio.shape[0] / sample_rate if sample_rate > 0 else 0.0
            self.signals.progress.emit(10, 100)

            if self._cancelled:
                self.signals.cancelled.emit()
                return

            # Stage 2: Transcribe ──────────────────────────────────────
            self.signals.stage_changed.emit(PipelineStage.TRANSCRIBING.value)
            transcriber = Transcriber(
                model_size=self.settings.model_size,
                device=self.settings.device,
                compute_type=self.settings.compute_type,
            )
            transcriber.load_model()
            self.signals.model_loaded.emit(
                transcriber.model_size,
                transcriber._resolved_device,
                transcriber.fallback_reason,
            )

            if self._cancelled:
                self.signals.cancelled.emit()
                return

            # Map segment timestamps into the transcription progress band
            transcribe_start = 10
            transcribe_end = 70 if has_diarization else 95

            def on_transcribe_progress(current_sec: int, total_sec: int) -> None:
                if total_sec > 0:
                    fraction = current_sec / total_sec
                    pct = transcribe_start + int(
                        fraction * (transcribe_end - transcribe_start)
                    )
                    self.signals.progress.emit(pct, 100)

            result = transcriber.transcribe(
                audio,
                sample_rate=sample_rate,
                language=(
                    self.settings.language
                    if self.settings.language != "auto"
                    else None
                ),
                beam_size=self.settings.beam_size,
                vad_filter=self.settings.vad_filter,
                progress_callback=on_transcribe_progress,
            )
            self.signals.progress.emit(transcribe_end, 100)

            if self._cancelled:
                self.signals.cancelled.emit()
                return

            # Stage 3 & 4: Diarize + Align ────────────────────────────
            if has_diarization:
                self.signals.stage_changed.emit(PipelineStage.DIARIZING.value)
                try:
                    diarizer = Diarizer(
                        hf_token=self.settings.hf_token,
                        device=transcriber._resolved_device,
                    )
                    diarizer.load_pipeline()
                    self.signals.progress.emit(75, 100)

                    if self._cancelled:
                        self.signals.cancelled.emit()
                        return

                    speaker_segments = diarizer.diarize(
                        waveform=audio, sample_rate=sample_rate
                    )
                    self.signals.progress.emit(85, 100)

                    self.signals.stage_changed.emit(PipelineStage.ALIGNING.value)
                    result.segments = align_segments(
                        result.segments, speaker_segments
                    )
                    result.num_speakers = len(
                        {s.speaker for s in result.segments if s.speaker}
                    )
                    self.signals.progress.emit(95, 100)
                except CoveyError as e:
                    logger.warning(
                        "Diarization failed, continuing without speakers: %s", e
                    )
                    self.signals.diarization_skipped.emit()
            else:
                logger.info("No HF token — skipping diarization")
                self.signals.diarization_skipped.emit()

            # Finalize ─────────────────────────────────────────────────
            result.audio_file = str(Path(self.audio_file).resolve())

            self.signals.progress.emit(100, 100)
            self.signals.stage_changed.emit(PipelineStage.DONE.value)
            self.signals.result_ready.emit(result)

        except CoveyError as e:
            logger.error("Pipeline error: %s", e)
            self.signals.error.emit(str(e))
        except Exception as e:
            logger.critical("Unexpected pipeline error", exc_info=True)
            self.signals.error.emit(f"Unexpected error: {e}")
        finally:
            self.signals.finished.emit()
