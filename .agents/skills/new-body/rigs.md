# A rig in a body file

Axes: x is the creature's left, y is up, z is forward. A person stands 1.8 units tall. Every
place is where it is on the standing body. The lowest point is put on the ground by itself.

| Key | What it holds |
| --- | --- |
| `about` | The shape in a few words. Claude reads it when it writes movements, so no looks |
| `cell` | Canvas: `tall`, `even` or `wide`, by the body's outline |
| `parts` | Name to part, each after the one it hangs from |
| `joints` | Name to joint |
| `animations` | `walk`, `attack`, `pain`, `death`. Bursting is added for you |

## Parts

| Kind | Keys |
| --- | --- |
| Ball | `at`, `size` (three radii: across, up, along); a thin one makes a wing or a fin |
| Tube | `from`, `to`, `radius` (at each end) |

- `parent` is the part it hangs from. `pivot` is the spot it turns about, when that is not
  its `at` or `from`.
- `mirror: true` makes a pair from the left one: `_l` and `_r` are added to the part and to
  its joints. Only parts in the middle (x is 0) may do without it, because half of the views
  are painted as mirror images.
- One part must be called `body` or `torso`. Horns or spikes on names starting with `head`,
  `horn`, `hand` or `foot` hold on to paint outside the shape best.

## Joints

| Key | What it holds |
| --- | --- |
| `part` | The part it moves, without `_l` or `_r` |
| `turn` | The axis it turns about, by the right-hand rule, in degrees |
| `move` | Instead of `turn`: the way it slides, by units |
| `range` | Lowest and highest, with 0 (standing) between |
| `does` | What a positive value does, on the left side |

| To do this | `turn` |
| --- | --- |
| Tip the top of an upright part forward, or a hanging part back | `[1, 0, 0]` |
| Swing a hanging part forward | `[-1, 0, 0]` |
| Raise a part that points left | `[0, 0, 1]` |
| Swing a part that points left forward | `[0, -1, 0]` |
| Raise a part that points along `[a, 0, b]` | `[-b, 0, a]` |

## Animations

Poses are written as in a movement: `keys`, each with `pose`, `hold` and, for the whole
creature, `turn`, `tilt`, `roll` and `lift`.

| Animation | How |
| --- | --- |
| `walk` with feet | `stride`, `legs` and `sway`; the poses are worked out so that no foot slides |
| `walk` without feet | `loop: true` and about 8 `keys`, with `lift` going up and down |
| `attack` | 5 keys held about 130, 230, 60, 180 and 160 ms |
| `pain` | 1 key: a recoil |
| `death` | 6 keys, ending flat on the ground. Blood is added for you |

Each entry in `legs` has `foot` (the last part of the leg), `joints` (all that place it: two
for a leg that only moves forward and back, three for one that sticks out), `height` of the
step, and `lands` (the step from 0 to 7 at which the left and the right foot come down). Half
of the feet should land at 0 and half at 4, neighbours apart.
