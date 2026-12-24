---
name: new-movement
description: Make or improve an animation for a sprite body, such as a wave, a salute, a taunt or a dance, by posing its joints and checking every frame by eye. Use when the person asks for a new movement, gesture, emote or animation, wants one changed, or types /new-movement.
argument-hint: <how it moves, and which body>
---

# New movement

> Needs no graphics card, ComfyUI or API key.

The request: $ARGUMENTS

A movement is one JSON file of key poses. Every creature with that kind of body can use it.
The dashboard's "A new movement" writes one blind; here you look at it and correct it.

## Movement only

Looks trip content filters, so the person keeps them out of this work. Never open anything
in `runs/`. If the request says what the creature looks like, use only how it moves, and
leave the rest out of the file and your replies.

## Steps

1. Work in a worktree (EnterWorktree), never in the checkout the worktrees hang off.
2. Find the kind: `humanoid`, `hunched`, `brute` and any body file with `like` are `biped`.
   Every other body is a kind of its own name. With no body named, take `biped`.
3. Read the kind's joints. They are in `sprite_bench/joints.py`, or under `joints` in
   `sprite_bench/bodies/<kind>.json`. Read one finished movement, such as
   `sprite_bench/movements/biped/wave.json`.
4. Write `sprite_bench/movements/<kind>/<name>.json`, name in small letters and dashes. To
   change one the person made in the dashboard, ask them to paste it; keep its name.
5. Draw it: `uv run sprite-bench look --template <body> --animations <name>`, for a biped
   on both `humanoid` and `brute`. An error names what to fix.
6. Read `logs/look/<body>/<name>.png`: poses run down, and the front, front-left, left and
   back run across. Its left side is blue and its right side orange. Fix and draw again
   until all of these hold:
   - Someone who has not read the request would name the movement from the outline alone.
   - Hands and feet end where the movement needs them, on the right side of the body.
   - The chest, hips and head follow the limbs, and no limb passes through the body.
   - Poses change evenly, slow at the ends and quick in the middle. A looping one has no
     jump from last to first; any other starts and ends near standing.
7. Run `python scripts/run-tests.py tests/test_gestures.py`. It checks every file.
8. Give the person the full path of the GIF, and say in a line what it shows. Take their
   notes and go back to step 5.
9. When they are happy, use the `land` skill. The movement is then a tick box in the
   dashboard for every creature with that body.

## Limits

There are no fingers and no face, a movement has at most 16 poses, and nothing is drawn
between them. If the request needs more, say so rather than approximating it silently.
