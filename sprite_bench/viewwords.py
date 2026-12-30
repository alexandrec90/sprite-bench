"""Turn words such as "snaps the fingers of the right hand" into a first-person movement.

Claude is asked as in `choreographer.py`, but for hands and fingers instead of a body.
"""

import json

from sprite_bench.choreographer import MODEL, NoAnswer, ask_claude, clamp
from sprite_bench.grasp import joints_of, rest_pose
from sprite_bench.joints import HOLD, Joints
from sprite_bench.movefiles import MAX_FRAMES, MAX_STEPS, held_weapon, read_move
from sprite_bench.playback import Move
from sprite_bench.viewmoves import built_in

EXAMPLES = ("cast", "punch", "swing", "reload")


def view_shape(holding: str) -> dict:
    """JSON schema of a movement. The limits are in the prompt and enforced afterwards."""
    joints = {name: {"type": "number"} for name in joints_of(held_weapon(holding))}
    pose = {"type": "object", "properties": joints, "additionalProperties": False}
    key = {
        "type": "object",
        "properties": {
            "hold": {"type": "integer"},
            "frames": {"type": "integer"},
            "pose": pose,
        },
        "required": ["hold", "frames", "pose"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"loop": {"type": "boolean"}, "keys": {"type": "array", "items": key}},
        "required": ["loop", "keys"],
        "additionalProperties": False,
    }


def _written(move: Move) -> str:
    keys = [{"hold": s.hold, "frames": s.frames, "pose": s.pose} for s in move.steps]
    return json.dumps({"loop": move.loop, "keys": keys})


def view_instructions(holding: str) -> str:
    weapon = held_weapon(holding)
    rest = rest_pose(weapon)
    joints = "\n".join(
        f"- {n}: {low} to {high}, rests at {rest[n]:g}; {what}"
        for n, (low, high, what) in joints_of(weapon).items()
    )
    known = built_in(weapon)
    examples = "\n\n".join(f"{n}:\n{_written(known[n])}" for n in EXAMPLES if n in known)
    held = (
        "Both hands are empty."
        if weapon is None
        else f"The hands hold a {weapon.name}. It leads: move it with the `w_` joints and the "
        "hands on it follow. A hand's own joints count only while that hand is off the weapon."
    )
    return f"""You animate the player's own two arms in a first-person game, as the player sees
them, by posing their joints. {held}
You are given a movement in words. Answer with its key poses, in order.

Joints, for `pose`. `_r` is the right hand, `_l` the left. A joint left out goes back to where
it rests. Angles are degrees, and a positive value does this:
{joints}

`frames`, 1 to {MAX_FRAMES}, is how many frames lead from the pose before into this one; those
between are worked out. `hold` is how long each stays, {HOLD[0]} to {HOLD[1]} milliseconds.
`loop` is true when the last pose leads back into the first and the movement repeats.

- Use at most {MAX_STEPS} poses. Quick actions take 1 or 2 frames of 30 to 50 milliseconds,
  slow ones 3 to 6 of 50 to 80.
- The view is 60 degrees from top to bottom. A hand is in sight when its `up` is higher than
  about -0.55 times its `ahead`; between -0.1 and -0.25 is a natural height.
- The view must stay clear in the middle except at the height of an action.
- Pose the fingers: they are large on the screen, so what they do tells the story.
- A hand that is not needed can stay where it rests.
- A movement that does not loop starts and ends at rest: an empty `pose`.

Examples of movements for these hands:
{examples}"""


def compose_view(text: str, holding: str, model: str = MODEL) -> dict:
    """A checked first-person movement for the words."""
    answer = ask_claude(view_instructions(holding), text, view_shape(holding), model)
    weapon = held_weapon(holding)
    limits: Joints = {"hold": (*HOLD, ""), "frames": (1, MAX_FRAMES, "")}
    try:
        keys = [
            {**clamp({n: v for n, v in key.items() if n != "pose"}, limits)}
            | {"pose": clamp(key["pose"], joints_of(weapon))}
            for key in answer["keys"]
        ]
        data = {**answer, "prompt": text, "keys": keys}
        read_move(data, weapon)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise NoAnswer(f"Claude's movement cannot be used: {error}") from error
    return data
