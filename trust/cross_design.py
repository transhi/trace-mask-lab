import design

LETTERS = tuple("ABCDEFGHIJKLMNOP")
_LETTER_SET = frozenset(LETTERS)
_REVERSE = {letter: LETTERS[-1 - index] for index, letter in enumerate(LETTERS)}
_GROUPS = (0, 1, 2, 3)
_REPLY_TAIL = "Reply with one letter (A to P)."


def canonical(letter, group):
    """Return the original A-P letter for a letter shown in the given group."""
    if not isinstance(letter, str) or letter not in _LETTER_SET:
        raise ValueError("letter must be an uppercase A-P letter")
    if type(group) is not int or group not in _GROUPS:
        raise ValueError("group must be an integer from 0 to 3")
    if group in (1, 3):
        return _REVERSE[letter]
    return letter


def _split_prompt(prompt):
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    try:
        message_and_options, tail = prompt.rsplit("\n\n", 1)
        message, option_block = message_and_options.rsplit("\n\n", 1)
    except ValueError as exc:
        raise ValueError("prompt is missing option or reply separators") from exc
    if not message:
        raise ValueError("prompt message must not be empty")
    if tail != _REPLY_TAIL:
        raise ValueError("unexpected reply instruction")
    return message, option_block, tail


def _parse_original_options(option_block):
    lines = option_block.split("\n")
    if len(lines) != len(LETTERS):
        raise ValueError("expected 16 original option lines")
    options = []
    labels = []
    for expected, line in zip(LETTERS, lines):
        prefix = expected + ". "
        if not line.startswith(prefix):
            raise ValueError("original option letters must be in A-P order")
        text = line[len(prefix) :]
        if not text:
            raise ValueError("option text must not be empty")
        labels.append(expected)
        options.append((expected, text))
    if len(labels) != len(set(labels)):
        raise ValueError("option labels must be distinct")
    if tuple(labels) != LETTERS:
        raise ValueError("original option letters must be in A-P order")
    return options


def _parse_any_options(option_block):
    lines = option_block.split("\n")
    if len(lines) != len(LETTERS):
        raise ValueError("expected 16 option lines")
    options = []
    labels = []
    for line in lines:
        if len(line) < 4 or line[1:3] != ". ":
            raise ValueError("malformed option line")
        label = line[0]
        if label not in _LETTER_SET:
            raise ValueError("option label outside A-P")
        text = line[3:]
        if not text:
            raise ValueError("option text must not be empty")
        options.append((label, text))
        labels.append(label)
    if len(labels) != len(set(labels)):
        raise ValueError("option labels must be distinct")
    if set(labels) != _LETTER_SET:
        raise ValueError("option labels must cover A-P exactly")
    return options


def _transform_options(options, group):
    if group == 0:
        return list(options)
    if group == 1:
        return [(canonical(label, group), text) for label, text in options]
    if group == 2:
        return list(reversed(options))
    return [(canonical(label, group), text) for label, text in reversed(options)]


def _render_prompt(message, options, tail):
    option_block = "\n".join(label + ". " + text for label, text in options)
    return message + "\n\n" + option_block + "\n\n" + tail


def _validate_rendered_prompt(prompt, group, expected_message):
    message, option_block, tail = _split_prompt(prompt)
    if message != expected_message:
        raise ValueError("option rewriting changed the protected message")
    if tail != _REPLY_TAIL:
        raise ValueError("option rewriting changed the reply instruction")
    options = _parse_any_options(option_block)
    labels = tuple(label for label, _ in options)
    expected_order = LETTERS if group in (0, 3) else tuple(reversed(LETTERS))
    if labels != expected_order:
        raise ValueError("unexpected option label order for group")
    return options


def _validate_entry(entry):
    if not isinstance(entry, dict):
        raise ValueError("each example must be a dict")
    for field in ("id", "variant", "gold", "prompt"):
        if field not in entry:
            raise ValueError("example is missing field: " + field)
    if type(entry["id"]) is not int:
        raise ValueError("id must be an integer")
    if type(entry["variant"]) is not int or not 0 <= entry["variant"] <= 4:
        raise ValueError("variant must be an integer from 0 to 4")
    if not isinstance(entry["gold"], str) or entry["gold"] not in _LETTER_SET:
        raise ValueError("gold must be an uppercase A-P letter")
    if not isinstance(entry["prompt"], str):
        raise ValueError("prompt must be a string")


def examples():
    source = design.examples()
    if not isinstance(source, list):
        raise ValueError("design.examples() must return a list")

    result = []
    for group in _GROUPS:
        for entry in source:
            _validate_entry(entry)
            message, option_block, tail = _split_prompt(entry["prompt"])
            options = _parse_original_options(option_block)
            transformed = _transform_options(options, group)
            rendered = _render_prompt(message, transformed, tail)
            _validate_rendered_prompt(rendered, group, message)
            if group == 0 and rendered != entry["prompt"]:
                raise ValueError("group 0 must preserve the original prompt")

            row = dict(entry)
            row["id"] = entry["id"]
            row["variant"] = 5 * group + entry["variant"]
            row["gold"] = canonical(entry["gold"], group)
            row["prompt"] = rendered
            result.append(row)

    if len(result) != 4 * len(source):
        raise ValueError("unexpected transformed example count")
    return result
