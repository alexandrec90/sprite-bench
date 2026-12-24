---
name: new-body
description: Make a new bare 3D body (doll) for sprites, such as a spider, a flying eye or a goblin, with its joints and basic animations, and check it from every side before anything is painted. Use when the person asks for a new body, doll, rig, skeleton or template, or types /new-body.
argument-hint: <the body's shape>
---

# New body

> Needs no graphics card, ComfyUI or API key.

The request: $ARGUMENTS

A body is one JSON file in `sprite_bench/bodies/`. SDXL later paints any number of creatures
over it. Your work ends at the bare body.

## Shape only

Looks trip content filters, so the person keeps them out of this work.

- Never open anything in `runs/`, and never ask what the creature will look like.
- If the request holds looks (skin, gore, clothes), use the shape in it and leave the rest
  out of the file, its `about` and your replies.

## Steps

1. Work in a worktree (EnterWorktree), never in the checkout the worktrees hang off.
2. Choose the kind:
   - Two arms and two legs: other proportions of an existing body. Copy
     `sprite_bench/bodies/goblin.json`. It gets every two-legged movement for free.
   - Anything else: a rig of its own. Read [rigs.md](rigs.md), then start from
     `sprite_bench/bodies/spider.json` (legs that walk) or
     `sprite_bench/bodies/flying-eye.json` (hovers).
3. Write `sprite_bench/bodies/<name>.json`, name in small letters and dashes.
4. Draw it: `uv run sprite-bench look --template <name>`. An error names what to fix.
   Its left side is blue and its right side orange.
5. Read `stand.png`, then each movement's `.png`, from `logs/look/<name>/`. Fix and draw
   again until all of these hold:
   - It is recognisable as an outline from the front, the side and the back.
   - Limbs are thick (radius 0.04 or more except at the tips) and stand clear of each other;
     thin or crowded ones get painted into one.
   - Every joint bends the way its `does` says, and nothing comes apart or passes through.
   - The attack winds up slowly, strikes fast and reaches forward. The corpse lies flat.
6. Run `python scripts/run-tests.py tests/test_bodies.py tests/test_gestures.py`. They check
   every file in the folder.
7. Give the person the full path of the GIFs and say in a few lines what you made. Take
   their notes and go back to step 4.
8. When they are happy, use the `land` skill. The body is then in the dashboard's list.
