"""
CLI entrypoint for VisionGuard Agent.

Runs the same PydanticAI orchestrator as the UI, but synchronously in the
terminal with a Rich status spinner and a printed final report.
"""

import os

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

from visionguard.agent.orchestrator import visionguard_agent
from visionguard.tools.state import PipelineState

load_dotenv()
# pydantic-ai Google provider expects GOOGLE_API_KEY; alias GEMINI_API_KEY for convenience
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

app = typer.Typer(
    help=(
        "VisionGuard — autonomous image-collection curation & privacy agent "
        "(anonymize, filter, audit for training / evaluation / inference)."
    ),
    add_completion=False,
    invoke_without_command=True,
)
console = Console()


def _execute(prompt: str) -> None:
    """
    Run one agent turn for ``prompt`` and print the final Markdown report.

    Creates a fresh ``PipelineState``, executes ``visionguard_agent.run_sync``,
    and writes the model output to stdout.

    :param prompt: Natural-language curation instruction (train / eval / infer prep).
    :return: ``None``. Side effects: terminal output and on-disk pipeline folders.
    """
    console.print(
        Panel.fit(
            "[bold cyan]VisionGuard Agent[/bold cyan]\n"
            "Image curation & local privacy anonymization\n"
            f"Prompt: {prompt}"
        )
    )
    state = PipelineState()

    with console.status("[bold green]Agent reasoning and running vision tools...[/bold green]"):
        result = visionguard_agent.run_sync(prompt, deps=state)

    console.print("\n[bold green]Final Report:[/bold green]")
    console.print(result.output)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prompt: str = typer.Argument(
        None,
        help="Natural language instruction for image curation (train/eval/infer).",
    ),
) -> None:
    """
    Default Typer entrypoint: ``python -m visionguard.cli "…"``.

    When no subcommand is invoked, requires a positional ``prompt`` and runs
    the agent. Without a prompt, prints help and exits with code 1.

    :param ctx: Typer context (used to detect nested subcommands / show help).
    :param prompt: Natural-language instruction, or ``None`` to show help.
    :return: ``None``.
    """
    if ctx.invoked_subcommand is not None:
        return
    if not prompt:
        typer.echo(ctx.get_help())
        raise typer.Exit(code=1)
    _execute(prompt)


@app.command("run")
def run(
    prompt: str = typer.Argument(
        ...,
        help="Natural language instruction for image curation (train/eval/infer).",
    ),
) -> None:
    """
    Explicit ``run`` subcommand with the same behaviour as the default callback.

    :param prompt: Natural-language curation instruction (required).
    :return: ``None``.
    """
    _execute(prompt)


if __name__ == "__main__":
    app()
