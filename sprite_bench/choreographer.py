"""Turn words such as "waves shyly" into a gesture, by asking Claude for joint angles.

It goes through the `claude` command, which is already signed in on this PC, so there is no
key to keep. Claude gets no tools and answers in a fixed shape; what it answers is brought
within the joint limits and checked before anything is drawn.
"""

import json
import shutil
import subprocess

from sprite_bench.gestures import SHIPPED
from sprite_bench.joints import BODY, HOLD, MAX_KEYS, Joints, joints_of, read_gesture
from sprite_bench.templates import TEMPLATES

MODEL = "opus"
TIMEOUT_SECONDS = 300
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class NoAnswer(ValueError):
    """Claude could not be asked, or its answer is of no use; the message says why."""


def _numbers(joints: Joints) -> dict:
    return {name: {"type": "number"} for name in joints}


def clamp(values: dict, joints: Joints) -> dict:
    """The numbers brought within their joints' limits; unknown names are left alone."""
    return {
        n: min(max(v, joints[n][0]), joints[n][1]) if n in joints else v for n, v in values.items()
    }


def answer_shape(kind: str) -> dict:
    """JSON schema of a gesture. Limits are in the prompt, and `within_limits` enforces them."""
    pose = {
        "type": "object",
        "properties": _numbers(joints_of(kind)),
        "additionalProperties": False,
    }
    key = {
        "type": "object",
        "properties": {"hold": {"type": "integer"}, "pose": pose, **_numbers(BODY)},
        "required": ["hold", "pose"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"loop": {"type": "boolean"}, "keys": {"type": "array", "items": key}},
        "required": ["loop", "keys"],
        "additionalProperties": False,
    }


def _listed(joints: Joints) -> str:
    return "\n".join(f"- {n}: {low} to {high}; {what}" for n, (low, high, what) in joints.items())


def instructions(kind: str) -> str:
    # Shipped examples only: an earlier poor attempt should not teach the next one.
    known = {p.stem: json.loads(p.read_text("utf-8")) for p in (SHIPPED / kind).glob("*.json")}
    rig = TEMPLATES[kind].rig if kind in TEMPLATES else None
    if rig is not None:
        known["attack"] = TEMPLATES[kind].moves["attack"]
    examples = "\n\n".join(f"{name}:\n{json.dumps(known[name])}" for name in sorted(known))
    body = f"{kind} ({rig.about})" if rig is not None else kind
    return f"""You animate a small game sprite, a {body}, by posing its joints.
You are given a movement in words. Answer with its key poses, in order.

Joints, for `pose`. Left and right are the creature's own. A joint left out rests as when
it stands. Angles are degrees unless a line says otherwise, and a positive value does this:
{_listed(joints_of(kind))}

The whole creature, beside `pose`; each is 0 when left out:
{_listed(BODY)}

`hold` is how long a pose stays on screen, {HOLD[0]} to {HOLD[1]} milliseconds.
`loop` is true when the last pose leads back into the first and the movement repeats.

- Each pose is one frame and nothing is drawn between them: use 4 to 10 poses, at most
  {MAX_KEYS}, and change a joint by no more than about 50 degrees between slow poses.
- The sprite is about 64 pixels tall and has no fingers or face, so make the silhouette tell
  the story: exaggerate, and let the chest, hips and head follow the limbs.
- It is seen from all eight sides, so prefer limbs held clear of the body.
- The lowest point is put on the ground by itself, so bend both legs to crouch or kneel, and
  use `lift` only for a jump.
- A movement that does not loop starts near the standing pose and returns to it.

Examples of this body's movements:
{examples}"""


def within_limits(data: dict, kind: str) -> dict:
    """Bring numbers that are a little too bold back to what the body can do."""
    limits: Joints = {**BODY, "hold": (*HOLD, "")}
    keys = []
    for key in data["keys"]:
        body = clamp({n: v for n, v in key.items() if n != "pose"}, limits)
        keys.append({**body, "pose": clamp(key["pose"], joints_of(kind))})
    return {**data, "keys": keys}


def ask_claude(system: str, text: str, shape: dict, model: str = MODEL) -> dict:
    """One answer in the given shape."""
    claude = shutil.which("claude")
    if claude is None:
        raise NoAnswer("writing a movement needs the `claude` command, which is not installed")
    command = [claude, "-p", "--model", model, "--safe-mode", "--no-session-persistence"]
    command += ["--tools", "", "--output-format", "json"]
    command += ["--system-prompt", system, "--json-schema", json.dumps(shape)]
    try:
        # The words go in through stdin, so that none of them can be read as an option.
        done = subprocess.run(  # noqa: S603 - fixed command, no shell
            command,
            input=text,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_SECONDS,
            check=False,
            creationflags=NO_WINDOW,
        )
    except subprocess.TimeoutExpired as error:
        raise NoAnswer(f"Claude did not answer within {TIMEOUT_SECONDS} seconds") from error
    except OSError as error:
        raise NoAnswer(f"could not start Claude: {error}") from error
    return read_reply(done.stdout, done.stderr)


def read_reply(out: str, err: str = "") -> dict:
    """The structured part of what `claude -p --output-format json` printed."""
    try:
        reply = json.loads(out)
    except ValueError:
        reply = None
    if not isinstance(reply, dict):
        raise NoAnswer(f"Claude said: {(err or out).strip()[:300] or 'nothing'}")
    answer = reply.get("structured_output")
    if reply.get("is_error") or not isinstance(answer, dict):
        raise NoAnswer(f"Claude gave no movement: {str(reply.get('result'))[:300]}")
    return answer


def compose(text: str, kind: str, model: str = MODEL) -> dict:
    """A checked gesture for the words."""
    answer = ask_claude(instructions(kind), text, answer_shape(kind), model)
    try:
        data = {"prompt": text, **within_limits(answer, kind)}
        read_gesture(data, kind)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise NoAnswer(f"Claude's movement cannot be used: {error}") from error
    return data
