# -*- coding: utf-8 -*-
"""Offline test for the per-window logic in nodes.py.

Stubs the bits of ComfyUI that nodes.py imports at module level, then drives the two callbacks the
way comfy/context_windows.py does:

    EXECUTE_START(handler, model, x_in, conds, timestep, model_options)
    for each window:
        for each cond dict:
            resized = cond["model_conds"].copy()
            for key, value in resized.items():
                r = RESIZE_COND_ITEM(key, value, window, x_in, device, resized)
                if r is not None: resized[key] = r

Run: <python> test_slicer.py
"""

import sys
import types
import numpy as np

# ----------------------------------------------------------------- stubs
comfy = types.ModuleType("comfy")
cw = types.ModuleType("comfy.context_windows")
pe = types.ModuleType("comfy.patcher_extension")


class ContextFuseMethods:
    PYRAMID = "pyramid"
    LIST_STATIC = ["pyramid", "relative", "flat", "overlap-linear"]


class IndexListCallbacks:
    EXECUTE_START = "execute_start"
    RESIZE_COND_ITEM = "resize_cond_item"


cw.ContextFuseMethods = ContextFuseMethods
cw.IndexListCallbacks = IndexListCallbacks


class WrappersMP:
    DIFFUSION_MODEL = "diffusion_model"


pe.WrappersMP = WrappersMP
pe.add_callback_with_key = lambda *a, **k: None
pe.get_all_callbacks = lambda key, callbacks: callbacks.get(key, [])
comfy.context_windows = cw
comfy.patcher_extension = pe
sys.modules["comfy"] = comfy
sys.modules["comfy.context_windows"] = cw
sys.modules["comfy.patcher_extension"] = pe

import nodes  # noqa: E402


# ----------------------------------------------------------------- fakes
NF = 209  # latent frames of the whole source/target
NA = 126  # latent frames of the audio target


class Window:
    def __init__(self, index_list):
        self.index_list = index_list
        self.total_frames = NF


class Handler:
    cond_retain_index_list = []


class XIn:
    """Just enough of a latent: the text swap only reads .device."""
    device = "cuda"


class Text:
    """Stand-in for a text embedding tensor."""

    def __init__(self, tag, shape=(1, 12, 8)):
        self.tag, self.shape = tag, shape

    def to(self, *a, **k):
        device = k.get("device", a[0] if a else "?")
        return Text("%s@%s" % (self.tag.split("@")[0], device), self.shape)

    def detach(self):
        return self


class CondReg:
    """comfy.conds.CONDRegular"""

    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return CondReg(cond)


class CondConst:
    """comfy.conds.CONDConstant"""

    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return CondConst(cond)


class DM:
    def __init__(self, calls):
        self.calls = calls

    def preprocess_text_embeds(self, text):
        self.calls.append(text.tag)
        return Text("pre:" + text.tag, (1, 12, 5376))


class Model:
    """No keyframes in these tests: the model's own resize returns None."""

    def __init__(self):
        self.text_calls = []
        self.diffusion_model = DM(self.text_calls)

    def get_dtype_inference(self):
        return "bf16"

    def resize_cond_for_context_window(self, *a, **k):
        return None


def make_payload(n_images=2):
    refs = [{"kind": "video", "latent_t": NF, "latent_h": 4, "latent_w": 3, "ref_audio_t": 0,
             "latent": np.zeros((1, 24, NF, 4, 3)), "audio_latent": None}]
    for i in range(n_images):
        refs.append({"kind": "image", "latent_h": 4, "latent_w": 3,
                     "latent": np.full((1, 24, 1, 4, 3), i + 1.0)})
    return {"refs": refs, "layout": "sentinel-layout",
            "cond_video_latents": [r["latent"] for r in refs], "cond_audio_latents": []}


def make_cond(n_images=2, rest=None):
    """One cond dict the way convert_cond/extra_conds leave it at sampling time."""
    c = {"cross_attn": Text("first"), "model_conds": {}}
    if rest is not None:
        c["minimax_prompt_rest"] = rest
    c["model_conds"]["c_crossattn"] = CondReg(Text("pre:first"))
    c["model_conds"]["minimax_payload"] = CondConst(make_payload(n_images))
    return c


def resize_cond(on_resize, cond, window, x_in):
    """Mimic IndexListContextHandler.get_resized_cond for a single cond dict."""
    resized = cond["model_conds"].copy()
    for key, value in list(resized.items()):
        r = on_resize(key, value, window, x_in, "cpu", resized)
        if r is not None:
            resized[key] = r
    return resized


def run_step(on_start, on_resize, windows, conds):
    """One sampling step: EXECUTE_START, then every window in order."""
    on_start(Handler(), Model(), XIn(), conds, None, {})
    return [resize_cond(on_resize, conds[0][0], w, XIn()) for w in windows]


def describe(resized):
    payload = resized["minimax_payload"].cond
    refs = payload["refs"]
    return ([(b["kind"], int(b["latent"].shape[2])) for b in refs],
            len(payload["cond_video_latents"]),
            "layout" in payload)


def text_of(resized):
    return getattr(resized["c_crossattn"].cond, "tag", resized["c_crossattn"].cond)


def main():
    ok = True

    def check(name, got, want):
        nonlocal ok
        good = got == want
        ok = ok and good
        print(("PASS " if good else "FAIL ") + name)
        if not good:
            print("   got :", got)
            print("   want:", want)

    w0, w1, w2 = Window(list(range(0, 124))), Window(list(range(85, 209))), Window(list(range(170, NF)))

    # ---- refs: only the first window keeps <Picture 1> + <Picture 2>
    on_start, on_resize = nodes._make_source_slicer(slice_source=True, extra_refs_first_window_only=True)
    step = run_step(on_start, on_resize, [w0, w1, w2], [[make_cond()]])
    check("window 0 keeps both images, source sliced",
          describe(step[0]), ([("video", 124), ("image", 1), ("image", 1)], 3, False))
    check("window 1 drops <Picture 2>",
          describe(step[1]), ([("video", 124), ("image", 1)], 2, False))
    check("window 2 drops <Picture 2> (short tail window: 39 frames)",
          describe(step[2]), ([("video", 39), ("image", 1)], 2, False))

    # ---- a second sampling step starts counting windows over
    step2 = run_step(on_start, on_resize, [w0, w1], [[make_cond()]])
    check("step 2: window 0 is the first window again",
          describe(step2[0]), ([("video", 124), ("image", 1), ("image", 1)], 3, False))
    check("step 2: window 1 still trimmed",
          describe(step2[1]), ([("video", 124), ("image", 1)], 2, False))

    # ---- option off: legacy behaviour
    on_start, on_resize = nodes._make_source_slicer(True, False)
    step = run_step(on_start, on_resize, [w0, w1], [[make_cond()]])
    check("option off: window 1 keeps both images",
          describe(step[1]), ([("video", 124), ("image", 1), ("image", 1)], 3, False))

    # ---- slice_source off, trimming on
    on_start, on_resize = nodes._make_source_slicer(False, True)
    step = run_step(on_start, on_resize, [w0, w1], [[make_cond()]])
    check("slice_source off: window 1 still trims the second image",
          describe(step[1]), ([("video", NF), ("image", 1)], 2, False))

    # ---- one image only: nothing to drop
    on_start, on_resize = nodes._make_source_slicer(True, True)
    step = run_step(on_start, on_resize, [w0, w1], [[make_cond(1)]])
    check("single image: window 0 keeps it",
          describe(step[0]), ([("video", 124), ("image", 1)], 2, False))
    check("single image: window 1 only slices the source",
          describe(step[1]), ([("video", 124), ("image", 1)], 2, False))

    # ---- the incoming payload is never mutated in place
    cond = make_cond()
    payload = cond["model_conds"]["minimax_payload"].cond
    on_start(Handler(), Model(), XIn(), [[cond]], None, {})
    resize_cond(on_resize, cond, w1, XIn())
    check("original payload untouched (still 3 refs, full source, layout kept)",
          (len(payload["refs"]), int(payload["refs"][0]["latent"].shape[2]), payload["layout"]),
          (3, NF, "sentinel-layout"))

    # ---- text: no second prompt -> nothing touched
    on_start, on_resize = nodes._make_source_slicer(True, True)
    step = run_step(on_start, on_resize, [w0, w1], [[make_cond(rest=None)]])
    check("no prompt_rest: window 0 keeps its text", text_of(step[0]), "pre:first")
    check("no prompt_rest: window 1 keeps its text", text_of(step[1]), "pre:first")

    # ---- text: second prompt on every window after the first
    model_needed = None
    on_start, on_resize = nodes._make_source_slicer(True, True)
    cond = make_cond(rest=Text("rest"))
    model_needed = Model()
    on_start(Handler(), model_needed, XIn(), [[cond]], None, {})
    got = [resize_cond(on_resize, cond, w, XIn()) for w in (w0, w1, w2)]
    check("prompt_rest: window 0 keeps the first prompt", text_of(got[0]), "pre:first")
    check("prompt_rest: window 1 speaks the second prompt", text_of(got[1]), "pre:rest@cuda")
    check("prompt_rest: window 2 speaks the second prompt", text_of(got[2]), "pre:rest@cuda")
    check("prompt_rest: text preprocessing runs once for the whole run",
          model_needed.text_calls, ["rest@cuda"])

    # ---- text: a cond that does not carry the second prompt is left alone (e.g. a real negative)
    on_start, on_resize = nodes._make_source_slicer(True, True)
    positive, negative = make_cond(rest=Text("rest")), make_cond(rest=None)
    on_start(Handler(), Model(), XIn(), [[positive], [negative]], None, {})
    neg = resize_cond(on_resize, negative, w1, XIn())
    check("cond without prompt_rest keeps its text", text_of(neg), "pre:first")

    # ---- text: works with both reference switches off
    on_start, on_resize = nodes._make_source_slicer(False, False)
    cond = make_cond(rest=Text("rest"))
    on_start(Handler(), Model(), XIn(), [[cond]], None, {})
    got = [resize_cond(on_resize, cond, w, XIn()) for w in (w0, w1)]
    check("switches off: refs untouched (layout kept since nothing changed), text still swapped",
          (describe(got[1]), text_of(got[1])),
          (([("video", NF), ("image", 1), ("image", 1)], 3, True), "pre:rest@cuda"))

    # ---- single-window run keeps everything
    on_start, on_resize = nodes._make_source_slicer(True, True)
    step = run_step(on_start, on_resize, [w0], [[make_cond(rest=Text("rest"))]])
    check("single-window run keeps both images and the first prompt",
          (describe(step[0])[1], text_of(step[0])), (3, "pre:first"))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
