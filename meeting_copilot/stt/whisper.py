"""``faster-whisper`` backend implementing :class:`~meeting_copilot.stt.base.STTEngine`.

Why lazy loading?
    ``faster_whisper`` (and its CTranslate2 backend) imports ~150 MB of
    native code and may download model weights on first use. We don't want
    every ``import meeting_copilot`` (e.g. for a unit test that mocks STT)
    to pay that cost. The model is loaded inside ``transcribe()`` on the
    first call and cached on the instance.

Privacy note: this engine runs entirely on the user's machine — no audio
or transcript content is ever transmitted. **One exception**: on the very
first run, the model weights are downloaded from Hugging Face (a single
HTTPS GET that leaks your IP address and the fact that you're using
Whisper). For air-gapped deploys, pre-download the weights and set
``HF_HUB_OFFLINE=1`` before running.

Threading model:
    The :class:`FasterWhisperEngine` instance is safe to share across
    threads — :meth:`_ensure_model_loaded` uses double-checked locking so
    only one thread ever constructs the underlying ``WhisperModel``. The
    ``WhisperModel`` itself is thread-safe according to faster-whisper.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from meeting_copilot.config import Settings
from meeting_copilot.errors import STTError
from meeting_copilot.models import Segment, Transcript
from meeting_copilot.stt.base import SegmentCallback

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


class FasterWhisperEngine:
    """Local STT engine backed by `faster-whisper <https://github.com/SYSTRAN/faster-whisper>`_.

    Construct via :meth:`from_settings` for the standard path, or pass
    explicit args for tests. The :class:`~faster_whisper.WhisperModel` is
    lazy-loaded on the first :meth:`transcribe` call.
    """

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        compute_type: str = "int8",
        device: str = "auto",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> None:
        """Configure (but don't load) the model.

        :param model_name: faster-whisper model id, e.g. ``"large-v3-turbo"``,
            ``"medium"``, ``"large-v3"``.
        :param compute_type: CTranslate2 compute_type. ``"int8"`` for CPU,
            ``"bfloat16"`` for modern CUDA GPUs.
        :param device: ``"auto"``, ``"cpu"``, or ``"cuda"``. ``"auto"``
            picks GPU if available; on Apple Silicon falls back to CPU
            (CTranslate2 has no Metal support yet).
        :param beam_size: Decoder beam size; higher = slower + marginally better.
        :param vad_filter: Skip silence with Whisper's VAD. Disable if
            VAD is dropping legitimate speech.
        """
        self._model_name = model_name
        self._compute_type = compute_type
        self._device = device
        self._beam_size = beam_size
        self._vad_filter = vad_filter

        self._model: WhisperModel | None = None
        # Double-checked-locking guard for thread-safe lazy load. Phase 4
        # FastAPI may serve concurrent requests; without this lock two
        # threads can both observe ``_model is None`` and double-load the
        # model (slow + may OOM on GPU).
        self._model_lock = threading.Lock()

    # --- factory ---------------------------------------------------------

    @classmethod
    def from_settings(cls, settings: Settings) -> FasterWhisperEngine:
        """Build an engine from a :class:`Settings` instance.

        Reads ``stt_model``, ``stt_compute_type``, ``stt_device``,
        ``stt_beam_size``, and ``stt_vad_filter`` from the settings.
        """
        return cls(
            model_name=settings.stt_model,
            compute_type=settings.stt_compute_type,
            device=settings.stt_device,
            beam_size=settings.stt_beam_size,
            vad_filter=settings.stt_vad_filter,
        )

    # --- public API ------------------------------------------------------

    @property
    def model_name(self) -> str:
        """The model identifier this engine is configured to use."""
        return self._model_name

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        on_segment: SegmentCallback | None = None,
    ) -> Transcript:
        """Transcribe ``audio_path`` to a :class:`Transcript`.

        See :class:`~meeting_copilot.stt.base.STTEngine.transcribe` for the
        contract. All exceptions raised by the underlying engine are wrapped
        in :class:`STTError` to give the CLI / API a single failure surface.
        """
        if not audio_path.exists():
            raise STTError(f"Audio file not found: {audio_path}")
        if not audio_path.is_file():
            raise STTError(f"Audio path is not a file: {audio_path}")

        # Normalise the language hint up-front; faster-whisper's language
        # codes are exclusively lowercase and a stray "ZH" otherwise crashes
        # deep inside the decoder with a less-helpful error.
        language_hint = language.lower().strip() if language else None

        model = self._ensure_model_loaded()

        logger.info(
            "Transcribing %s (model=%s, language=%s)",
            audio_path.name,
            self._model_name,
            language_hint or "auto-detect",
        )

        try:
            segments_iter, info = model.transcribe(
                str(audio_path),
                language=language_hint,
                beam_size=self._beam_size,
                vad_filter=self._vad_filter,
            )

            # Stream-iterate so callers can show real-time progress; capture
            # converted segments as we go. Validation errors from converting
            # individual segments — and the final Transcript — are caught
            # below so the CLI sees a single STTError surface.
            segments: list[Segment] = []
            for raw in segments_iter:
                seg = self._to_segment(raw)
                segments.append(seg)
                if on_segment is not None:
                    on_segment(seg)

            full_text = "".join(s.text for s in segments).strip()

            transcript = Transcript(
                text=full_text,
                language=info.language,
                duration_seconds=float(info.duration),
                segments=segments,
                model_name=self._model_name,
                audio_filename=audio_path.name,
                language_probability=float(info.language_probability)
                if info.language_probability is not None
                else None,
            )
        except ValidationError as e:
            raise STTError(
                f"Engine produced an invalid transcript for {audio_path.name}: {e}"
            ) from e
        except Exception as e:
            raise STTError(f"Transcription of {audio_path.name} failed: {e}") from e

        logger.info(
            "Transcribed %.1fs of audio into %d segments (%d chars)",
            transcript.duration_seconds,
            len(segments),
            len(full_text),
        )

        return transcript

    # --- internals -------------------------------------------------------

    def _ensure_model_loaded(self) -> WhisperModel:
        """Load the WhisperModel on first use; reuse on subsequent calls.

        Wrapping the import keeps cold-import time of ``meeting_copilot``
        small (faster-whisper drags in ~150 MB of native libs).

        Thread-safe: uses double-checked locking. The fast path (model
        already loaded) takes no lock; only the rare cold-start path
        synchronises.
        """
        # Fast path — already loaded, no lock needed.
        if self._model is not None:
            return self._model

        with self._model_lock:
            # Re-check inside the lock: another thread may have loaded
            # while we were waiting.
            if self._model is not None:
                return self._model

            try:
                # Imported here so unit tests that don't touch STT don't pay
                # the import cost (or need faster-whisper installed).
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise STTError(
                    "faster-whisper is not installed; run `uv sync` to install it."
                ) from e

            logger.info(
                "Loading Whisper model %s (compute_type=%s, device=%s)…",
                self._model_name,
                self._compute_type,
                self._device,
            )

            try:
                self._model = WhisperModel(
                    self._model_name,
                    device=self._device,
                    compute_type=self._compute_type,
                )
            except Exception as e:
                raise STTError(
                    f"Failed to load Whisper model {self._model_name!r}: {e}"
                ) from e

            return self._model

    @staticmethod
    def _to_segment(raw: Any) -> Segment:
        """Convert a faster-whisper segment object to our Pydantic :class:`Segment`.

        ``raw`` is a ``faster_whisper.transcribe.Segment`` namedtuple. We pull
        out only the fields we need; downstream consumers don't care about
        token-level info or per-segment confidence.

        Pydantic validates the result, so any malformed segment from the
        engine (e.g. ``end < start``) raises :class:`pydantic.ValidationError`,
        which :meth:`transcribe` wraps in :class:`STTError`.
        """
        return Segment(
            id=raw.id,
            start=raw.start,
            end=raw.end,
            text=raw.text,
        )
