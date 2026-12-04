"""Backend-neutral session ports. Core never imports SDK, MuJoCo or HTTP."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Callable


@dataclass(frozen=True)
class CaptureSpec:
    group: str
    names: tuple[str, ...]
    total: int
    simulation_only: bool
    alignment_before_capture: bool = False
    requires_start_checks: bool = False


class Job(Protocol):
    def poll(self) -> int | None: ...
    def stop(self) -> None: ...


class CaptureBackend(Protocol):
    spec: CaptureSpec
    def preview(self, directory: Path, publish: Path) -> Job: ...
    def capture(self, directory: Path, publish: Path) -> tuple[Job, Path]: ...


class Solver(Protocol):
    def start(self, dataset: Path, output: Path, log: Path) -> Job: ...


class Preview(Protocol):
    def frame(self) -> dict: ...
    def clear(self) -> None: ...
    def image(self, name: str) -> tuple[int, bytes] | None: ...
