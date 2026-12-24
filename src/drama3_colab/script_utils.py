"""Fish Audio Drama 3 prompt validation, formatting, and multi-speaker script parsing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

_SPEAKER_TAG_RE = re.compile(r"<\|speaker:(\d+)\|>")
_FORBIDDEN_TOKENS = ("<|im_start|>", "<|im_end|>")
_LANG_TAG_RE = re.compile(r"\[language:\s*[^\]]+\]\s*$", re.IGNORECASE)

SYNTAX_CHEATSHEET = """\
Fish Audio Drama 3 Prompt Syntax Reference
==========================================

1. Speaker Tags (up to 16 speakers: 0..15)
   <|speaker:0|> Ready?
   <|speaker:1|> Born ready.

2. Inline Point Cues (natural language — any wording works)
   Well, [sighs] fine, you win. [laughs]
   Wait... [short pause] did you hear that? [gasps]

3. Scoped Word-Level Modifiers
   Promise me <whisper>you won't tell anyone</whisper>.
   <slow>Read every single word carefully.</slow>

4. Line-Level Emotional / Style Direction
   [with bright eager excitement] We actually pulled it off!
   [warm, relaxed, like talking to an old friend] It's been a while.

5. Director's Note Format
   Direction: icy calm, measured pace.
   Line: So this is goodbye.

6. Language Hint (not spoken)
   Welcome back to the show. [language: en]
   Obrigado por esperar. [language: pt]

7. Phoneme Pinning (exact pronunciation)
   I am an <|phoneme_start|>EH1 N JH AH0 N IH0 R<|phoneme_end|>.

8. Multi-Turn Revisions & Edits (via `drama3 edit` / `drama3 revise`)
   Pass a previous take's acoustic tokens so the model preserves the speaker's
   voice and cadence while changing words or following a director's note.
"""


def validate_drama3_text(text: str) -> str:
    """Validate text against Drama 3 token rules before sending to Colab."""
    if not text or not text.strip():
        raise ValueError("Input text must not be empty.")

    for tok in _FORBIDDEN_TOKENS:
        if tok in text:
            raise ValueError(f"Input text contains reserved control token {tok!r}, which Drama 3 rejects.")

    for match in _SPEAKER_TAG_RE.finditer(text):
        idx = int(match.group(1))
        if idx < 0 or idx > 15:
            raise ValueError(
                f"Invalid speaker tag '<|speaker:{idx}|>': Drama 3 supports speaker indices 0 through 15."
            )
    return text


def format_directed_text(
    text: str,
    *,
    direction: Optional[str] = None,
    style: Optional[str] = None,
    language: Optional[str] = None,
    speaker: Optional[int] = None,
) -> str:
    """Apply optional convenience direction/style/language/speaker wrappers to text."""
    result = text.strip()
    if style:
        cleaned_style = style.strip().strip("[]")
        result = f"[{cleaned_style}] {result}"
    if direction:
        cleaned_dir = direction.strip()
        if not result.startswith("Direction:"):
            result = f"Direction: {cleaned_dir}\nLine: {result}"
    if speaker is not None:
        if not 0 <= speaker <= 15:
            raise ValueError(f"Speaker index must be 0..15, got {speaker}.")
        if not result.startswith("<|speaker:"):
            result = f"<|speaker:{speaker}|> {result}"
    if language and not _LANG_TAG_RE.search(result):
        result = f"{result} [language: {language.strip()}]"
    return validate_drama3_text(result)


def strip_leading_speaker_tag(text: str) -> str:
    return re.sub(r"^\s*<\|speaker:\d+\|>\s*", "", text)


def ensure_speaker_prefix(text: str, speaker_idx: int) -> str:
    cleaned = strip_leading_speaker_tag(text).strip()
    return f"<|speaker:{speaker_idx}|> {cleaned}"


def parse_dialogue_script(
    *,
    script_file: Optional[Path] = None,
    inline_text: Optional[str] = None,
) -> tuple[str, dict[str, int]]:
    """Parse either a plain-text Drama 3 script or a structured JSON dialogue file.

    JSON format supports either:
      - A list of turns: `[{"speaker": "alice", "direction": "whispering", "text": "..."}]`
      - An object: `{"speakers": ["alice", "bob"], "lines": [{"speaker": "alice", ...}]}`

    Returns `(formatted_drama3_text, speaker_name_to_index_map)`.
    """
    if script_file is not None and inline_text is not None:
        raise ValueError("Provide either --script FILE or inline TEXT, not both.")
    if script_file is None and not inline_text:
        raise ValueError("Provide either --script FILE or inline TEXT.")

    if inline_text is not None:
        return validate_drama3_text(inline_text.strip()), {}

    assert script_file is not None
    if not script_file.is_file():
        raise FileNotFoundError(f"Script file not found: {script_file}")

    raw = script_file.read_text(encoding="utf-8")
    if script_file.suffix.lower() != ".json":
        return validate_drama3_text(raw.strip()), {}

    data = json.loads(raw)
    name_to_idx: dict[str, int] = {}

    if isinstance(data, dict):
        for s in data.get("speakers") or []:
            key = str(s).strip()
            if key not in name_to_idx:
                name_to_idx[key] = len(name_to_idx)
        turns = data.get("lines") or data.get("turns") or []
    elif isinstance(data, list):
        turns = data
    else:
        raise ValueError("Dialogue JSON must be a list of lines or an object with a 'lines' array.")

    if not turns:
        raise ValueError("Dialogue JSON contains no lines.")

    rendered_lines: list[str] = []
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"Line {i} in dialogue JSON must be an object.")
        spk_raw = turn.get("speaker", 0)
        if isinstance(spk_raw, int) or (isinstance(spk_raw, str) and spk_raw.isdigit()):
            spk_idx = int(spk_raw)
        else:
            spk_name = str(spk_raw).strip()
            if spk_name not in name_to_idx:
                name_to_idx[spk_name] = len(name_to_idx)
            spk_idx = name_to_idx[spk_name]
        if not 0 <= spk_idx <= 15:
            raise ValueError(f"Dialogue exceeds Drama 3's 16-speaker limit (got index {spk_idx}).")

        line_text = str(turn.get("text", "")).strip()
        if not line_text:
            continue
        direction = turn.get("direction") or turn.get("style")
        language = turn.get("language")
        if direction:
            line_text = f"[{str(direction).strip().strip('[]')}] {line_text}"
        if language:
            line_text = f"{line_text} [language: {str(language).strip()}]"
        rendered_lines.append(f"<|speaker:{spk_idx}|> {line_text}")

    joined = "\n".join(rendered_lines)
    return validate_drama3_text(joined), name_to_idx


def parse_speaker_assignment(
    spec: str, name_to_idx: dict[str, int]
) -> tuple[int, str, Optional[str]]:
    """Parse `--speaker KEY=TARGET` into `(speaker_index, voice_or_audio, optional_transcript)`.

    Accepted forms:
      - `0=alice` (saved voice name)
      - `narrator=alice` (character name from JSON script mapped to index)
      - `1=bob.wav::Exact transcript of Bob.` (inline audio + transcript)
    """
    if "=" not in spec:
        raise ValueError(
            f"Invalid --speaker value {spec!r}. Expected INDEX_OR_NAME=VOICE_OR_WAV[::TRANSCRIPT]."
        )
    key_part, val_part = spec.split("=", 1)
    key = key_part.strip()
    if key.isdigit():
        idx = int(key)
    elif key in name_to_idx:
        idx = name_to_idx[key]
    else:
        raise ValueError(
            f"Unknown speaker {key!r}. Use an integer 0..15 or a speaker name defined in the JSON script."
        )
    if not 0 <= idx <= 15:
        raise ValueError(f"Speaker index must be 0..15, got {idx}.")

    if "::" in val_part:
        audio_part, transcript = val_part.split("::", 1)
        return idx, audio_part.strip(), transcript.strip()
    return idx, val_part.strip(), None
