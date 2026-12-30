"""Talk to a local ComfyUI: build its workflow graph, start it if needed, fetch images."""

import contextlib
import hashlib
import io
import json
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from pydantic_settings import BaseSettings, SettingsConfigDict

CHECKPOINT = "sd_xl_base_1.0.safetensors"
VAE = "sdxl_vae_fp16_fix.safetensors"
CONTROLNET = "controlnet-union-sdxl-promax.safetensors"
IPADAPTER = "ip-adapter-plus_sdxl_vit-h.safetensors"
CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
MODEL_FILES = {
    "checkpoints": CHECKPOINT,
    "vae": VAE,
    "controlnet": CONTROLNET,
    "ipadapter": IPADAPTER,
    "clip_vision": CLIP_VISION,
}
INPUT_FOLDER = "sprite-bench"


class ComfyError(RuntimeError):
    """ComfyUI is missing, unreachable, or rejected or failed a job."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    comfyui_dir: Path = Path.home() / "Tools" / "ComfyUI"
    comfyui_url: str = "http://127.0.0.1:8188"
    checkpoint: str = CHECKPOINT


@dataclass(frozen=True)
class PaintJob:
    """One SDXL generation. Image fields are names ComfyUI's input folder knows."""

    prompt: str
    negative: str
    guide: str | None  # none for a picture that no template holds, such as a window
    size: tuple[int, int]
    seed: int = 1
    steps: int = 28
    cfg: float = 6.0
    control_strength: float = 0.6
    control_end: float = 0.6
    reference: str | None = None
    reference_weight: float = 0.7
    style_only: bool = False  # take the reference's colours and brushwork, not what it shows
    init: str | None = None
    mask: str | None = None
    graded: bool = False  # greys in the mask take that share of `denoise`
    denoise: float = 1.0
    checkpoint: str = CHECKPOINT


def build_workflow(job: PaintJob) -> dict[str, dict]:
    """The job as a ComfyUI API graph. The saved file also opens in ComfyUI's own editor."""
    graph: dict[str, dict] = {}

    def add(name: str, kind: str, **inputs: object) -> str:
        graph[name] = {"class_type": kind, "inputs": inputs}
        return name

    add("model", "CheckpointLoaderSimple", ckpt_name=job.checkpoint)
    add("vae", "VAELoader", vae_name=VAE)
    add("positive", "CLIPTextEncode", text=job.prompt, clip=["model", 1])
    add("negative", "CLIPTextEncode", text=job.negative, clip=["model", 1])
    wanted, unwanted = ["positive", 0], ["negative", 0]
    if job.guide:
        add("guide", "LoadImage", image=job.guide)
        add("control_file", "ControlNetLoader", control_net_name=CONTROLNET)
        add("control", "SetUnionControlNetType", control_net=["control_file", 0], type="depth")
        add(
            "guided",
            "ControlNetApplyAdvanced",
            positive=["positive", 0],
            negative=["negative", 0],
            control_net=["control", 0],
            image=["guide", 0],
            strength=job.control_strength,
            start_percent=0.0,
            end_percent=job.control_end,
            vae=["vae", 0],
        )
        wanted, unwanted = ["guided", 0], ["guided", 1]
    model = "model"
    if job.reference:
        add("reference", "LoadImage", image=job.reference)
        add("ip_file", "IPAdapterModelLoader", ipadapter_file=IPADAPTER)
        add("ip_vision", "CLIPVisionLoader", clip_name=CLIP_VISION)
        model = add(
            "ip_model",
            "IPAdapterAdvanced",
            model=["model", 0],
            ipadapter=["ip_file", 0],
            image=["reference", 0],
            clip_vision=["ip_vision", 0],
            weight=job.reference_weight,
            weight_type="style transfer" if job.style_only else "linear",
            combine_embeds="concat",
            start_at=0.0,
            end_at=1.0,
            embeds_scaling="V only",
        )
    if job.graded:
        model = add("graded", "DifferentialDiffusion", model=[model, 0])
    width, height = job.size
    if job.init:
        add("init", "LoadImage", image=job.init)
        latent = add("latent", "VAEEncode", pixels=["init", 0], vae=["vae", 0])
    else:
        latent = add("latent", "EmptyLatentImage", width=width, height=height, batch_size=1)
    if job.mask:
        add("mask", "LoadImageMask", image=job.mask, channel="red")
        latent = add("masked", "SetLatentNoiseMask", samples=[latent, 0], mask=["mask", 0])
    add(
        "sample",
        "KSampler",
        model=[model, 0],
        positive=wanted,
        negative=unwanted,
        latent_image=[latent, 0],
        seed=job.seed,
        steps=job.steps,
        cfg=job.cfg,
        sampler_name="dpmpp_2m",
        scheduler="karras",
        denoise=job.denoise if job.init else 1.0,
    )
    add("decode", "VAEDecode", samples=["sample", 0], vae=["vae", 0])
    add("save", "PreviewImage", images=["decode", 0])
    return graph


def missing_files(folder: Path) -> list[str]:
    """What a ComfyUI install still lacks, as paths relative to it."""
    wanted = [
        "main.py",
        ".venv/Scripts/python.exe",
        ".venv/Lib/site-packages/torch",
        "custom_nodes/ComfyUI_IPAdapter_plus",
    ]
    wanted += [f"models/{kind}/{name}" for kind, name in MODEL_FILES.items()]
    return [path for path in wanted if not (folder / path).exists()]


class Comfy:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.url = settings.comfyui_url.rstrip("/")

    def _call(self, path: str, body: dict | None = None, timeout: float = 30) -> bytes:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        request = urllib.request.Request(self.url + path, data, headers)  # noqa: S310 - the user's own configured server
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310 - same
                return reply.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:3000]
            raise ComfyError(f"ComfyUI answered {error.code} to {path}: {detail}") from error
        except OSError as error:
            raise ComfyError(f"cannot reach ComfyUI at {self.url}: {error}") from error

    def is_up(self) -> bool:
        try:
            self._call("/system_stats", timeout=3)
        except ComfyError:
            return False
        return True

    def put_image(self, image: Image.Image) -> str:
        """Place an image in ComfyUI's input folder, named by content so it is never stale."""
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        name = hashlib.sha256(buffer.getvalue()).hexdigest()[:20] + ".png"
        folder = self.settings.comfyui_dir / "input" / INPUT_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(buffer.getvalue())
        return f"{INPUT_FOLDER}/{name}"

    def run(self, job: PaintJob, timeout: float = 1800) -> Image.Image:
        body = {"prompt": build_workflow(job), "client_id": uuid.uuid4().hex}
        ticket = json.loads(self._call("/prompt", body))["prompt_id"]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            history = json.loads(self._call(f"/history/{ticket}"))
            if ticket in history:
                return self._collect(history[ticket])
            time.sleep(1)
        raise ComfyError(f"ComfyUI did not finish within {timeout:.0f} s")

    def _collect(self, entry: dict) -> Image.Image:
        images = entry.get("outputs", {}).get("save", {}).get("images", [])
        if not images:
            raise ComfyError(f"ComfyUI job failed: {json.dumps(entry.get('status', {}))[:3000]}")
        keys = {k: images[0][k] for k in ("filename", "subfolder", "type")}
        data = self._call("/view?" + urllib.parse.urlencode(keys))
        return Image.open(io.BytesIO(data)).convert("RGB")


@contextlib.contextmanager
def running(comfy: Comfy, log: Path, wait: float = 240) -> Iterator[Comfy]:
    """Use the ComfyUI that is already up, or start one and stop it afterwards."""
    if comfy.is_up():
        yield comfy
        return
    folder = comfy.settings.comfyui_dir
    missing = missing_files(folder)
    if missing:
        raise ComfyError(f"ComfyUI at {folder} is incomplete, missing: {', '.join(missing)}")
    port = urllib.parse.urlsplit(comfy.url).port or 8188
    log.parent.mkdir(parents=True, exist_ok=True)
    python = folder / ".venv" / "Scripts" / "python.exe"
    command = [str(python), "main.py", "--port", str(port), "--disable-auto-launch"]
    with log.open("w", encoding="utf-8") as sink:
        process = subprocess.Popen(command, cwd=folder, stdout=sink, stderr=sink)  # noqa: S603 - fixed command
        try:
            deadline = time.monotonic() + wait
            while not comfy.is_up():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise ComfyError(f"ComfyUI did not start; see {log}")
                time.sleep(1)
            yield comfy
        finally:
            process.terminate()
            process.wait(timeout=30)
