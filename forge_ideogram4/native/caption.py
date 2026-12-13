# Ideogram 4 support for Forge Neo
# A prompt typed as one of Ideogram's JSON captions, kept whole.
#
# Two things that run before the text encoder read a JSON caption as their own syntax. Forge's comment remover
# (Settings > Comments, on by default) cuts every line at its first "#" or "//", and a caption's colors are
# "#RRGGBB": a minified caption loses everything from its first color on. sd-dynamic-prompts reads the braces as
# variant brackets and drops them. Either way the model gets a broken caption.
#
# keep_whole runs from the script's before_process_batch: after every extension's process(), where those two do
# their work, and before Forge takes the extra networks (<lora:...>) out of the prompts, so a LoRA tag written after
# a caption on the same line comes back with it and still loads. A prompt is put back only when what the extensions
# made of it is exactly the typed prompt (with the job's styles) less its comments, its braces or both; a wildcard,
# a variant, an expansion or a rewrite makes the two differ, and the prompt is left as it came. Text after the JSON
# object keeps the comment remover's treatment.
#
# The Prompt Expansion extension does the same in its own process() (its typedjson.py, the same author's); a prompt
# it has already put back is found whole here and left alone. eduardoabreu81's ideogram-forge-neo (AGPL-3.0) guards
# captions too, at setup_conds.

import json
import re

# Forge's own two expressions (modules/processing_scripts/comments.py)
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT = re.compile(r"[^\S\n]*(#|//).*")
SPACES = re.compile(r"\s+")
# what sd-dynamic-prompts reads in the text after the object: variants and wildcards
DYNAMIC_SYNTAX = re.compile(r"[{}]|__[^_\s][^\s]*?__")

# (the typed prompt's attributes, tried in order; the job's list; the batch's list; the first prompt's attribute;
# negative)
FIELDS = (
    (("prompt",), "all_prompts", "prompts", "main_prompt", False),
    (("negative_prompt",), "all_negative_prompts", "negative_prompts", "main_negative_prompt", True),
    # Forge copies the prompt into an empty Hires prompt, and the comment remover then overwrites the copy
    (("hr_prompt", "prompt"), "all_hr_prompts", None, None, False),
    (("hr_negative_prompt", "negative_prompt"), "all_hr_negative_prompts", None, None, True),
)
MARK = "ideogram4_captions_kept"
TYPED = "ideogram4_typed_prompts"


def split_object(text):
    """(the leading JSON object with the whitespace before it, the text after it), or None when the text does not
    begin with a JSON object."""
    if not isinstance(text, str):
        return None
    body = text.lstrip()
    if not body.startswith("{"):
        return None
    try:
        value, end = json.JSONDecoder().raw_decode(body)
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    cut = len(text) - len(body) + end
    return text[:cut], text[cut:]


def strip_comments(text: str) -> str:
    """What Forge's comment remover makes of a text."""
    return LINE_COMMENT.sub("", BLOCK_COMMENT.sub("", text))


def flat(text: str) -> str:
    """A text less its braces and the shape of its whitespace, which is all sd-dynamic-prompts takes from a caption."""
    return SPACES.sub(" ", text.replace("{", "").replace("}", "")).strip()


def only_read_as_syntax(expected: str, found: str) -> bool:
    """Whether found is expected with nothing done to it but comments removed, braces dropped, or both. Every
    character that is left is compared: a prompt another extension rewrote, even after its first "#", is not it."""
    return flat(found) in (flat(expected), flat(strip_comments(expected)))


def restored(expected: str, found: str, comments: bool = True):
    """The prompt to use in place of found, or None to leave found as it is.

    expected: the prompt as typed, with the job's styles. found: what the extensions made of it. comments: whether
    Forge's comment remover is on (it then also applies to the text after the object)."""
    if not isinstance(found, str) or found == expected:
        return None
    parts = split_object(expected)
    if parts is None:
        return None
    head, tail = parts
    whole = head + (strip_comments(tail) if comments else tail)
    if found == whole or not only_read_as_syntax(expected, found):
        return None
    if found != strip_comments(expected) and DYNAMIC_SYNTAX.search(tail):
        # sd-dynamic-prompts worked on the text after the object too; what it made of that is not known apart
        return None
    return whole


def capture(p) -> None:
    """Note the prompts as typed, from before_process: the comment remover overwrites the Hires prompts themselves."""
    names = {name for typed_names, *_ in FIELDS for name in typed_names}
    setattr(p, TYPED, {name: getattr(p, name, None) for name in names})


def _typed(p, name: str, index: int):
    """The prompt as typed: the captured one, or the job's own where nothing was captured or the field was empty
    (Forge fills an empty Hires prompt from the prompt later)."""
    captured = getattr(p, TYPED, None)
    value = captured.get(name) if isinstance(captured, dict) else None
    if value in (None, "", []):
        value = getattr(p, name, None)
    if isinstance(value, (list, tuple)):
        return value[index] if index < len(value) else None
    return value


def keep_whole(p, style, negative_style, comments: bool = True, batch_number: int = 0) -> int:
    """Put back the JSON captions of a job that were cut or lost their braces; returns how many prompts changed.

    style, negative_style: Forge's prompt_styles.apply_styles_to_prompt and apply_negative_styles_to_prompt."""
    styles = list(getattr(p, "styles", None) or [])
    hires = bool(getattr(p, "enable_hr", False))
    start = batch_number * int(getattr(p, "batch_size", 1) or 1)
    changed = 0
    for typed_names, all_name, batch_name, main_name, negative in FIELDS:
        if all_name.startswith("all_hr_") and not hires:
            continue
        found = getattr(p, all_name, None)
        if not isinstance(found, list) or not found:
            continue
        styler = negative_style if negative else style
        before = list(found)
        for index, text in enumerate(before):
            for name in typed_names:
                typed = _typed(p, name, index)
                if not isinstance(typed, str) or split_object(typed) is None:
                    continue
                whole = restored(styler(typed, styles), text, comments)
                if whole is not None:
                    found[index] = whole
                    changed += 1
                    break
        if found == before:
            continue
        if main_name and getattr(p, main_name, None) == before[0]:
            setattr(p, main_name, found[0])
        batch = getattr(p, batch_name, None) if batch_name else None
        if isinstance(batch, list):
            # this batch's prompts were sliced from the job's before this hook ran
            for offset, text in enumerate(batch):
                index = start + offset
                if index < len(before) and text == before[index]:
                    batch[offset] = found[index]
    if changed and not getattr(p, MARK, False):
        setattr(p, MARK, True)
        print("[Ideogram 4] JSON caption kept as typed: its # colors or its braces had been read as prompt comments "
              "or variants by Forge's comment remover or sd-dynamic-prompts")
    return changed
