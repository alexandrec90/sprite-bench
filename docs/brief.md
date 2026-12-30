# Brief

## Purpose

Make 2.5D game sprites (one creature seen from eight directions) that agree with each
other from angle to angle. Image models paint well but change details between images. This
project compares ways to fix that, end to end, **before** settling on one.

## How it works

1. **Guide:** a creature template made of ellipsoids and tapered elliptic limbs is posed
   and rendered from 0, 45, 90, 135 and 180 degrees.
2. **Paint:** any painter turns the guides into five frames.
3. **Correct:** frames are cut out, aligned to the guide and, optionally, repainted from
   the front, side and back views through the guide's surface.
4. **Finish:** shrink, one shared palette, mirrored rotations, PNGs and a turntable.

Every painter runs through every correction, and one page shows them all.

**Animate** paints only the standing pose, whole and wounded. Every key pose moves the same
ellipsoids, so each pixel looks its colour up at the same spot on the standing body.

## Decisions

| Decision | Reason |
| --- | --- |
| No 3D-generation service | The guide only supplies shape and pose, so primitives do |
| Painters are swappable | No workflow is chosen until results have been seen |
| Local SDXL through ComfyUI | Runs in 8 GB of video memory, has masks, seeds and depth control |
| Outside images are imported by hand | Chat image models look good but have no stable local hook |
| Depth guide released partway (`--control-end`) | Followed to the end, limbs look like tubes |
| Paint is blended per surface point | One point then gets one colour in every view |
| Paint outside the guide is kept as is | Horns and spikes have no guide surface to share through |
| Animation frames are never painted one by one | Separate paintings flicker; one carried painting cannot |
| Loose paint moves with the nearest ellipsoid, hands, feet and head first | Horns follow the head, and fingers the hand rather than the thigh beside it |
| Hips, chest and head move in the walk and attack | With only the limbs swinging, the body looked stiff |
| Gashes are drawn after SDXL's wounds | SDXL adds blood but hardly opens the body |
| Death and gib have one angle | A corpse seen from one side is the genre's convention, and an eighth of the work |
| Looks and movement are separate prompts | A pose named in the painting prompt gets painted into the standing figure, and a movement kept apart suits every creature with that body |
| Movements come from Claude as joint angles, not from an image or video model | Drawn frames would bring back the flicker that carrying one painting avoids |
| Claude is never told what a creature looks like | Monsters trip content filters, often without a reason given; it gets the movement's words and the joints only |
| Claude is reached through its signed-in command | No API key to keep on this PC |
| New bodies are data, made through a skill and not the dashboard | They are few, much depends on each, and they need rounds of looking and correcting |
| Bodies and skill-made movements are kept in the repository | They are for good, and the tests then check every one |
| A walk is worked out from where the feet should be | Hand-posed legs slide, most of all with eight of them |
| Loose paint that clearly matches the leg stays off the hand | A trouser edge beside the hand rose with it in a wave |
| The dashboard runs jobs one at a time, each as its own command | They share one graphics card, and a crash or a cancel then ends only that job |

## Out of scope for now

Training a model, and exporting to an engine's archive.

## Open questions

- Does one five-figure image agree with itself better than five separate, larger images?
- Is SDXL's look good enough, or is an imported concept or sheet needed?
- How much do features outside the guide (horns, spikes) still jump between angles?
- Can a painted look survive motion? Enemies must be seen from all sides, and flat things
  such as windows and paintings should match them. `painterly` compares carrying one
  painting with repainting the key poses.
- Which sprite height hides the remaining mismatch while keeping the detail wanted?

## Milestones

1. One standing creature through every option, judged by eye.
2. Choose a painter and a correction; tune the guide strength.
3. Walk and attack poses, sharing paint between poses as well as angles.
4. More templates, and proportions set from the command line.
