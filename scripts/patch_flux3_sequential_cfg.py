"""Install the per-sample FLUX 3 sequential CFG option."""

from pathlib import Path
import sys

from patch_flux3_text_offload import MODEL, TOOLKIT, patch_source, require_version


PIPELINE = MODEL.parent / "src" / "pipeline.py"
ENGINE = Path("extensions_built_in/inference_engine/engine.py")

OLD_PREDICT = b'''            x_in = x.to(dtype).repeat(cfg_batch, 1, 1)
            pred = transformer(
                ctx=ctx,
                ctx_ids=ctx_ids,
                timesteps_ctx=ts_ctx,
                x_image=x_in,
                x_image_ids=ids,
                x_image_timesteps=t_curr
                * torch.ones(x_in.shape[:2], device=device, dtype=dtype),
                **cond_kwargs,
            )
            v = pred["x_image"].float()
            if do_cfg:
                v_uc, v_c = v.chunk(2)
'''
NEW_PREDICT = b'''            x_in = x.to(dtype).repeat(image_batch, 1, 1)
            x_ts = t_curr * torch.ones(x_in.shape[:2], device=device, dtype=dtype)
            predictions = [
                transformer(
                    ctx=text,
                    ctx_ids=text_ids,
                    timesteps_ctx=text_ts,
                    x_image=x_in,
                    x_image_ids=ids,
                    x_image_timesteps=x_ts,
                    **cond_kwargs,
                )["x_image"].float()
                for text, text_ids, text_ts in text_batches
            ]
            v = predictions[0]
            if do_cfg:
                v_uc, v_c = predictions if sequential_cfg else v.chunk(2)
'''


def install(toolkit=TOOLKIT):
    require_version(toolkit)
    patch_source(toolkit / PIPELINE, [
        (
            b"        sigmas: Optional[List[float]] = None,\n        **kwargs,",
            b"        sigmas: Optional[List[float]] = None,\n        sequential_cfg: bool = False,\n        **kwargs,",
        ),
        (
            b"        cfg_batch = ctx.shape[0]\n",
            b"""        cfg_batch = ctx.shape[0]
        sequential_cfg = sequential_cfg and do_cfg and cfg_batch == 2
        image_batch = 1 if sequential_cfg else cfg_batch
        text_batches = [(ctx, ctx_ids, ts_ctx)]
        if sequential_cfg:
            # Keep the common text padding and token positions from batched CFG.
            text_batches = [
                (ctx[i:i + 1], ctx_ids[i:i + 1], ts_ctx[i:i + 1]) for i in range(2)
            ]
""",
        ),
        (
            b"        ids = ids.repeat(cfg_batch, 1, 1).to(device)",
            b"        ids = ids.repeat(image_batch, 1, 1).to(device)",
        ),
        (
            b"""                "x_image_cond": xc.repeat(cfg_batch, 1, 1),
                "x_image_cond_ids": xc_ids.repeat(cfg_batch, 1, 1),
                "x_image_cond_timesteps": xc_ts.repeat(cfg_batch, 1),""",
            b"""                "x_image_cond": xc.repeat(image_batch, 1, 1),
                "x_image_cond_ids": xc_ids.repeat(image_batch, 1, 1),
                "x_image_cond_timesteps": xc_ts.repeat(image_batch, 1),""",
        ),
        (OLD_PREDICT, NEW_PREDICT),
    ])
    patch_source(toolkit / MODEL, [(
        b"            ctrl_imgs=ctrl_imgs,\n            alpha=alpha,",
        b"""            ctrl_imgs=ctrl_imgs,
            sequential_cfg=gen_config.extra_kwargs.get("sequential_cfg") is True,
            alpha=alpha,""",
    )])
    patch_source(toolkit / ENGINE, [(
        b'''                    "guidance_scale": gen.guidance_scale,
                    "seed": gen.seed,
                    "num_frames": gen.num_frames,
''',
        b'''                    "guidance_scale": gen.guidance_scale,
                    "seed": gen.seed,
                    "num_frames": gen.num_frames,
                    **({"extra_kwargs": {"sequential_cfg": True}}
                       if arch == "flux3" and gen.extra_kwargs.get("sequential_cfg") is True else {}),
''',
    )])


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
