# Sprite Bench

Test bench for making consistent multi-angle 2.5D game sprites from primitive 3D guides and swappable image painters

See [docs/brief.md](docs/brief.md) for why it exists and how it works.

## Use

```bash
uv run sprite-bench check                       # is ComfyUI in place?
uv run sprite-bench guide --out runs/guide      # guide sheet + prompt for a chat image model
uv run sprite-bench run                         # every painter x every correction
```

`run` starts ComfyUI if it is not already up, and ends by printing the path of an
`index.html` that shows all results. Painters that need an image you have not given are
listed as skipped.

| To test | Add |
| --- | --- |
| Images made elsewhere | `--import sheet.png`, or five files ordered front to back |
| A concept image steering SDXL | `--reference concept.png` |
| Only some options | `--painters sdxl-sheet,import --corrections align,project` |
| Another body or pose | `--template hunched --pose attack1` |
| Another creature | `--subject "..."` |
| Limbs that look like tubes | lower `--control-strength` or `--control-end` |
| Another roll of the dice | `--seed 2` |

Templates: `humanoid`, `hunched`, `brute`, `quadruped`, `floater`, `goblin`, `spider`,
`flying-eye`.

### Custom bodies

A body is a JSON file in `sprite_bench/bodies/`: other proportions of a two-legged body, or
parts and joints of its own. In Claude Code, `/new-body` writes one from words, looks at it
from every side and corrects it. `/new-movement` does the same for a movement. Describe only
the shape or the movement there, never the looks.

```bash
uv run sprite-bench look --template spider      # draw a bare body and its movements
```

## Animate

```bash
uv run sprite-bench animate --subject "..." --height 96
```

Paints the creature standing and once more wounded, then carries both paintings through
every frame. `index.html` previews the result; `sprites/` holds the PNGs and
`offsets.json`, which says where each one touches the ground, how long to show it (`ms`)
and whether its animation repeats (`loop`). Keep those times: a slow wind-up and a very short strike give the attack its weight.

| Animation | Frames | Angles | Letters |
| --- | --- | --- | --- |
| `walk` | 8 | 8 | A-H |
| `attack` | 5 | 8 | I-M |
| `pain` | 1 | 8 | N |
| `death` | 6 | 1 | O-T |
| `gib` | 6 | 1 | U-Z |

Letters run in the order the animations are asked for, so they shift if you leave some out.
A set of more than 26 frames uses two letters for every frame, `AA`, `AB` and so on.
File names are the name, the frame letter, then the angle: 1-8, or 0 for every angle.

| To change | Add |
| --- | --- |
| Which animations | `--animations walk,death` |
| Who paints | `--painter import --import sheet.png` |
| How it looks once hurt | `--wounds "..."`, `--wound-strength 0.7` |
| Blood colour | `--blood 2faa20` |
| The file names | `--name IMPX` |

`--painter flat` needs no GPU and shows the motion alone. With `flat` or `import`, ComfyUI
is not started and the wounds are drawn without AI. Walk and attack poses are in
`sprite_bench/gait.py`, the rest in `sprite_bench/motion.py`.

### Custom movements

What a creature looks like and how it moves are separate prompts. SDXL paints the first;
Claude turns the second into joint angles, and no image model sees it.

```bash
uv run sprite-bench motion --subject "waves shyly, then looks away" --save-as wave-shy
uv run sprite-bench animate --source runs/<earlier result> --animations walk,attack,wave-shy
```

- `motion` saves the movement and previews it on a plain body. Run it again with the same
  name to replace a poor one. It needs the `claude` command, signed in.
- `--source` uses the painting of an earlier result, so nothing is painted and no graphics
  card is needed. Name every animation the set should hold: letters start from A again.
- A movement works for every template with the same body: `humanoid`, `hunched`, `brute` and
  `goblin` share theirs. `spider` and `flying-eye` each need their own.

| Body | Ready to use |
| --- | --- |
| two-legged | `wave`, `cheer`, `bow`, `point` |
| `quadruped` | `wag` |
| `floater` | `laugh` |

Those are JSON files in `sprite_bench/movements/`; new ones go to `runs/motions/`, which git
ignores. Move a file across to keep it for good. The joints and their limits are in
`sprite_bench/joints.py`. There are no fingers and no face, so a thumbs-up or a smile
cannot be shown.

## First person

```bash
uv run sprite-bench hands                                    # bare hands: blows and spells
uv run sprite-bench hands --holding pistol --subject "..." --weapon "..."
uv run sprite-bench hands --holding sword --arm-from runs/<earlier result>
```

Every frame is a whole painting, hand and weapon together, as in Doom: a posed 3D scene is only the
sketch under it. SDXL first paints one picture in the style, `style.png`, and every frame follows
its brushwork. A frame starts from the paint of the frames before it, so scars and rivets stay
where they are. It takes half a minute to two minutes a frame, and a run that was cut off goes on where it stopped; the large paintings are kept in
`paintings/`.

The sketch comes from one right hand, painted palm and back, and the weapon painted from two or
three sides. Fingers are jointed, so hands cast spells, grip, and leave a weapon to
reload it. `sprites/offsets.json` gives each sprite's top-left corner (`x`, `y`) on a `screen`
of that size, with `ms` and `loop` as above.

| Holding | Movements, besides `raise`, `lower` and `idle` |
| --- | --- |
| `none` | `punch`, `jab`, `cast`, `weave` |
| `sword` | `swing`, `stab` |
| `club` | `swing` |
| `pistol`, `shotgun`, `rifle` | `fire`, `reload` |

| To change | Add |
| --- | --- |
| How it is painted | `--style "ink and watercolour"`; the default is Frank Frazetta's oils |
| Whose brushwork to follow | `--style-from runs/<earlier result>/style.png`, or any picture. Use one for the whole game |
| How far frames stray from the sketch | `--freedom 0.6`; 0 shows the 3D model itself, in seconds |
| The screen | `--screen 480x270` |
| The arm, the weapon | `--subject "scaly green arm"`, `--weapon "rusty sword"` |
| The colour of magic | `--glow 4aa8ff` |
| Which paintings to use again | `--arm-from FOLDER`, `--weapon-from FOLDER` |
| Who paints | `--painter flat`, or `import` with `--import-arm` and `--import-weapon` |

To paint by hand or in a chat model, run `--painter flat` first: `arm-guide.png` and
`weapon-guide.png` are the guides. A movement in words works here too, and is kept for
those hands:

```bash
uv run sprite-bench motion --holding none --subject "snaps the right hand's fingers" --save-as snap
```

A new weapon is an entry in `sprite_bench/weapons.py`: its boxes, rods and balls, and where
the hands hold it; how it rests on the screen is in `sprite_bench/grasp.py`. Every result has a
`grip.png`, the hands from all around, to fit the grip by.

The arm is sculpted, from [MakeHuman](https://github.com/makehumancommunity/makehuman)'s CC0
body, and paint is kept to its outline. `python scripts/make_arm.py --muscle 0.5` makes a slimmer
one, 1.5 a bulkier one; arms painted before then no longer fit.

## Painterly test

```bash
uv run sprite-bench painterly --subject "..."
```

Tries one movement at 500 px, in full colour with soft edges, and makes it two ways:
`carried`, which is what `animate` does, and `repainted`, where SDXL paints every key pose
again. `index.html` shows both, alone and in a scene with flat pictures in the same style.
"Paint drift" is how much the colour of one spot on the body changes from frame to frame.
The result is for judging the look; it does not show on the dashboard. A run that was stopped
goes on where it was when given the same options and `--out` folder.

| To change | Add |
| --- | --- |
| Movement and angles | `--animation walk --angles 0,90` |
| How far a repainted pose may stray | `--change 0.4` |
| How strongly the frames in between are painted over, or not at all | `--heal 0.2`, `--heal 0` |
| How closely both keep to the standing painting | `--likeness 0.9` |
| The style of everything | `--look "..."` |
| The flat pictures and their wall | `--flat "..." "..." --wall "..."` |
| Only the movement, on the same painting | `--source runs/<earlier result>` |

## Dashboard

<http://127.0.0.1:8020> shows every model in `runs/`, takes a prompt, and runs what you ask
for one job at a time, with its stage and output. devkit's dashboard gateway starts it when
the page is opened. Without the gateway: `uv run sprite-bench dashboard`. Run only one at a
time, since each would work through the same queue.

- The queue is `runs/queue.json`. Jobs go on after the page is closed, and one cut off by a
  restart runs again.
- Each job's output is kept in `logs/jobs/`.
- **Create > A new movement** takes a movement in words. **Animate this painting again**, on a
  model's page, gives that model more movements without repainting it.
- Painters that need an image (`-ref`, `import`) are for the command line only, and so is
  making first-person hands. Their results are shown.
- It runs on the PC with the graphics card; other PCs reach it at the same address.

## ComfyUI

Expected in `~/Tools/ComfyUI` (set `COMFYUI_DIR` to move it), with its own `.venv` holding
CUDA PyTorch and the `ComfyUI_IPAdapter_plus` custom node. Model files, from Hugging Face:

| Folder in `models/` | Saved as | From |
| --- | --- | --- |
| `checkpoints` | `sd_xl_base_1.0.safetensors` | `stabilityai/stable-diffusion-xl-base-1.0` |
| `vae` | `sdxl_vae_fp16_fix.safetensors` | `madebyollin/sdxl-vae-fp16-fix`, `sdxl_vae.safetensors` |
| `controlnet` | `controlnet-union-sdxl-promax.safetensors` | `xinsir/controlnet-union-sdxl-1.0`, `diffusion_pytorch_model_promax.safetensors` |
| `ipadapter` | `ip-adapter-plus_sdxl_vit-h.safetensors` | `h94/IP-Adapter`, `sdxl_models/` |
| `clip_vision` | `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | `h94/IP-Adapter`, `models/image_encoder/model.safetensors` |

Any other SDXL checkpoint works too: put it in `checkpoints` and set `CHECKPOINT`.

Generated from [devkit](https://github.com/alexandrec90/devkit)'s project
template. The agent harness in `scripts/hooks/` is vendored from there — see
`CLAUDE.md`, "Vendored agent harness".

## Quick start

```bash
cp .env.example .env          # then fill in the placeholders
uv sync --all-extras          # creates .venv from the committed uv.lock
# no uv? pip install -e ".[dev]" works, but resolves fresh instead of from the lock
pytest
```

From devkit's checkout, `python scripts/devkit_project.py --project sprite-bench <action>`
runs any shared action here (`--help` names them), with its failure kept under `logs/`.


## Layout

```text
sprite_bench/                  application code
tests/                tests
scripts/                 project scripts (Python, each with tests)
scripts/hooks/           vendored agent harness — edit upstream in devkit
.devkit.toml      the per-project harness seam (NOT vendored)
```

## CI

`.github/workflows/pr-gate.yml` runs lint, tests, and the harness drift check on
every PR. The drift check is only meaningful when it can see devkit — if it prints
"nothing to do (skipping)", the gate is inert and the wiring needs fixing. Locally,
where `DEVKIT_DIR` is usually unset, `pre-commit run devkit-drift --all-files` is the
same check against the devkit rev pinned in `.pre-commit-config.yaml`.

`.github/dependabot.yml` opens weekly dependency PRs, and
`.github/workflows/dependabot-automerge.yml` merges every one of them once the gate
passes, majors included: the gate is the review, so keep it covering what you care
about. To hold one bump back, close it or comment `@dependabot ignore this major
version`: a removed `automerge` label comes back on Dependabot's next rebase.

That auto-merge workflow is **vendored** from devkit, so `sync-devkit.py --check`
compares it byte-for-byte and editing it here shows up as drift. Keep the gate's title
`PR Gate`: the auto-merge workflow waits on it by name, and a rename makes the merge job
inert without turning anything red.

`.github/actions/setup-python-env/` is **yours**, by contrast. devkit shipped it through
that same channel for one release and pulled it back out when two projects turned out to
install in ways `uv sync` cannot express, so it now arrives from `templates/` as a
one-shot copy: nothing compares it, and rewriting its steps to match how this project
installs is the supported move rather than drift. What owning it costs is the other
direction — later devkit fixes to that file never reach here.
