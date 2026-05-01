"""Typer CLI entry point — ``meeting-copilot run input.mp3 -o notes.md``.

Layered on top of :mod:`meeting_copilot.pipeline`:

- ``run`` is the only command for now (Phase 3). Future phases may add
  ``serve`` (FastAPI) and ``bot`` (Slack/Teams) without touching this
  module's ``run`` implementation.
- Domain exceptions map to distinct exit codes so shell scripts can
  branch on failure mode (see :data:`EXIT_CODES`).
- Two-stage progress: a rich.progress bar that switches from
  "Transcribing audio..." to "Extracting notes..." driven by the
  ``on_*`` callbacks the pipeline exposes.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)

from meeting_copilot.config import Settings, get_settings
from meeting_copilot.errors import (
    ConfigError,
    ExtractionError,
    LLMError,
    MeetingCopilotError,
    ProviderNotImplementedError,
    STTError,
)
from meeting_copilot.formatters import to_markdown
from meeting_copilot.logging import configure_logging
from meeting_copilot.models import Segment

# Exit codes — kept distinct so shell automation / CI can branch on them.
# Add new codes above 10; 0-9 are reserved for the pipeline's primary errors.
EXIT_OK = 0
EXIT_USAGE = 1
EXIT_STT = 2
EXIT_LLM = 3
EXIT_EXTRACTION = 4
EXIT_CONFIG = 5
EXIT_NOT_IMPLEMENTED = 6

EXIT_CODES: dict[type[Exception], int] = {
    STTError: EXIT_STT,
    LLMError: EXIT_LLM,
    ExtractionError: EXIT_EXTRACTION,
    ConfigError: EXIT_CONFIG,
    ProviderNotImplementedError: EXIT_NOT_IMPLEMENTED,
}

app = typer.Typer(
    name="meeting-copilot",
    help="會議錄音 → 自動筆記流水線（本機 STT + 本機 LLM）.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def _root_callback() -> None:
    """Root callback — forces typer to keep ``run`` as a subcommand.

    Without a callback, typer collapses a single-command app and exposes
    ``meeting-copilot input.mp3`` directly. We want ``meeting-copilot run
    input.mp3`` so future ``serve`` / ``bot`` commands fit naturally.

    Future global flags (``--config-path``, ``--quiet``) belong here so
    they apply to every subcommand. Per-command flags stay on their
    individual command.
    """


console = Console()
err_console = Console(stderr=True)


def _settings_for_cli(
    *,
    stt_model: str | None,
    llm_model: str | None,
    language: str | None,
) -> Settings:
    """Build a :class:`Settings`, overriding fields per CLI flags.

    CLI flags trump environment variables so a user can tweak a single run
    without editing ``.env``. Unset flags fall back to env-driven defaults.
    """
    base = get_settings()
    overrides: dict[str, object] = {}
    if stt_model is not None:
        overrides["stt_model"] = stt_model
    if llm_model is not None:
        overrides["ollama_model"] = llm_model
    if language is not None:
        overrides["language"] = language
    if not overrides:
        return base
    return base.model_copy(update=overrides)


@app.command()
def run(
    audio_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Audio file to transcribe (.mp3 / .wav / .m4a / .flac / .ogg / .webm).",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help=(
                "Where to write the Markdown notes. "
                "Defaults to '<audio_basename>.md' beside the audio."
            ),
        ),
    ] = Path(),
    stt_model: Annotated[
        str | None,
        typer.Option(help="Override STT model (e.g. medium, large-v3-turbo)."),
    ] = None,
    llm_model: Annotated[
        str | None,
        typer.Option(help="Override Ollama model (e.g. qwen2.5:7b-instruct)."),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option(help="Override audio language hint (ISO 639-1, e.g. 'zh' or 'en')."),
    ] = None,
    no_transcript: Annotated[
        bool,
        typer.Option(help="Omit the full transcript section from the Markdown output."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Verbose logging (DEBUG level)."),
    ] = False,
) -> None:
    """Transcribe ``AUDIO_PATH`` and produce structured Markdown notes."""
    configure_logging("DEBUG" if verbose else "INFO")
    logger = logging.getLogger(__name__)

    try:
        # Settings construction can raise ConfigError (translated from
        # pydantic.ValidationError) when env / .env is malformed; we want
        # those mapped to EXIT_CONFIG, not a generic exit.
        settings = _settings_for_cli(
            stt_model=stt_model, llm_model=llm_model, language=language
        )
        output_path = _resolve_output(output, audio_path)

        console.print(f"[bold]Meeting Copilot[/bold] — {audio_path.name} → {output_path}")
        console.print(
            f"  stt={settings.stt_model}  llm={settings.ollama_model}  "
            f"lang={settings.language or 'auto'}"
        )
        from meeting_copilot.pipeline import run_pipeline

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            stt_task = progress.add_task("Transcribing audio…", total=None)

            def _on_segment(seg: Segment) -> None:
                # Show the live cursor of the decoded audio in the progress bar.
                progress.update(
                    stt_task,
                    description=f"Transcribing audio… [{_format_seconds(seg.end)}]",
                )

            extract_task: TaskID | None = None

            def _on_extraction_start() -> None:
                nonlocal extract_task
                progress.update(
                    stt_task, description="Transcribing audio… done", completed=1, total=1
                )
                extract_task = progress.add_task("Extracting notes…", total=None)

            try:
                transcript, notes = run_pipeline(
                    audio_path=audio_path,
                    settings=settings,
                    language=settings.language or None,
                    on_stt_segment=_on_segment,
                    on_extraction_start=_on_extraction_start,
                )
            except BaseException:
                # Mark whichever stage was active as failed so the stuck
                # spinner doesn't sit there above the red error message.
                if extract_task is not None:
                    progress.update(
                        extract_task,
                        description="[red]Extracting notes… failed[/red]",
                        completed=1,
                        total=1,
                    )
                else:
                    progress.update(
                        stt_task,
                        description="[red]Transcribing audio… failed[/red]",
                        completed=1,
                        total=1,
                    )
                raise

            if extract_task is not None:
                progress.update(
                    extract_task, description="Extracting notes… done", completed=1, total=1
                )

        markdown = to_markdown(
            notes,
            source_filename=audio_path.name,
            transcript=transcript,
            include_transcript=not no_transcript,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")

        console.print(
            f"[green]✔[/green] Wrote {output_path} "
            f"({len(notes.summary_bullets)} bullets, {len(notes.action_items)} action items)"
        )
        raise typer.Exit(EXIT_OK)

    except MeetingCopilotError as e:
        code = _exit_code_for(e)
        err_console.print(f"[bold red]error:[/bold red] {e}")
        if verbose:
            logger.exception("pipeline failed")
        raise typer.Exit(code) from e


def _resolve_output(output: Path, audio_path: Path) -> Path:
    """Resolve the final output path.

    A bare ``Path()`` (typer's "no flag passed" sentinel, equivalent to
    ``Path('.')``) means "use the default": ``<audio basename>.md`` in the
    *current working directory*. Writing next to the audio file is tempting
    (1:1 mental model) but the project's ``samples/`` directory is
    gitignored, so users who run ``meeting-copilot run samples/x.mp3`` would
    silently produce an unstageable note file.
    """
    if output == Path():
        return Path.cwd() / audio_path.with_suffix(".md").name
    return output


def _exit_code_for(exc: Exception) -> int:
    """Map a domain exception to its CLI exit code.

    Falls back to ``EXIT_USAGE`` so a brand-new exception subclass that
    isn't yet in :data:`EXIT_CODES` still produces a non-zero exit
    instead of being treated as success.
    """
    for cls, code in EXIT_CODES.items():
        if isinstance(exc, cls):
            return code
    return EXIT_USAGE


def _format_seconds(s: float) -> str:
    total = int(s)
    m, s_rem = divmod(total, 60)
    return f"{m:02d}:{s_rem:02d}"


def main() -> None:
    """Console-script entry point — ``meeting-copilot``."""
    try:
        app()
    except KeyboardInterrupt:
        err_console.print("[yellow]Interrupted.[/yellow]")
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    main()
