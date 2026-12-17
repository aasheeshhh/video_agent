"""Plain data types shared across the pipeline."""

from collections.abc import Callable
from dataclasses import dataclass, field

# Called with (fraction complete in [0, 1], human-readable status message).
ProgressCallback = Callable[[float, str], None]


def format_timestamp(seconds: float) -> str:
    """Format seconds as `m:ss` or `h:mm:ss`."""
    total = max(int(seconds), 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


@dataclass(frozen=True)
class Segment:
    """A span of transcribed speech, timed relative to the start of the recording."""

    start: float
    end: float
    text: str


@dataclass
class Transcript:
    """A full transcript made of timed segments."""

    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    def to_timestamped_text(self) -> str:
        """One line per segment, prefixed with its start time."""
        return "\n".join(f"[{format_timestamp(s.start)}] {s.text}" for s in self.segments)
