#!/usr/bin/env python3
"""Source-level contract checks for the Ball-VAE CPU/CUDA wiring.

Guards the fixes that cannot be observed in the CPU test binary:
  * the CUDA forward kernel has a deterministic-mean (sample == 0) branch and
    the trainer exposes the eval-mean switch;
  * the live CPU trainer consumes wubu_hvae_log_density;
  * the CUDA backward accumulates the ball-InfoNCE gradient before the VAE
    backward so it is pulled through exp_0/log_0;
  * docs/BALL_VAE.md does not over-claim that train and eval paths match or
    that the eval-mean branch is wired on CUDA.
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(root, rel), "r", encoding="utf-8") as fh:
        return fh.read()


def main():
    errs = []
    cu = read("src/wubu_gpu_kernels.cu")
    model = read("src/wubu_model.c")
    hdr = read("src/wubu_gpu_backend.h")
    doc = read("docs/BALL_VAE.md")

    start = cu.find("wubu_t_ball_vae_fwd_kernel")
    if start < 0:
        errs.append("CUDA ball VAE forward kernel missing")
    else:
        body = cu[start:start + 4000]
        if "int sample" not in body:
            errs.append("CUDA ball VAE forward kernel has no sample flag")
        if "z[j] = mu[j]" not in body:
            errs.append("CUDA ball VAE forward kernel has no deterministic-mean branch")
        if "tr->ball_vae_eval_mean ? 0 : 1" not in cu:
            errs.append("CUDA trainer does not drive the deterministic-mean switch")
    if "wubu_cuda_trainer_set_ball_vae_eval_mean" not in cu:
        errs.append("CUDA eval-mean setter missing")
    if "wubu_cuda_trainer_set_ball_vae_eval_mean" not in hdr:
        errs.append("CUDA eval-mean setter not declared")

    if "wubu_hvae_log_density(" not in model:
        errs.append("live trainer does not call wubu_hvae_log_density")

    # Ball-InfoNCE backward must run before the VAE backward in the CUDA
    # backward function so its dL/dz passes through exp_0/log_0.
    bwd = cu.find("static int wubu_cuda_trainer_backward")
    if bwd >= 0:
        seg = cu[bwd:bwd + 20000]
        i_inf = seg.find("wubu_t_ball_infonce_bwd_kernel")
        i_vae = seg.find("wubu_t_ball_vae_bwd_kernel")
        if i_inf < 0 or i_vae < 0 or i_inf > i_vae:
            errs.append("CUDA ball-InfoNCE backward is not before the VAE backward")

    if "train and test paths match" in doc:
        errs.append("docs/BALL_VAE.md still claims train and test paths match")
    if "CPU+CUDA eval" in doc:
        errs.append("docs/BALL_VAE.md claims a CPU+CUDA eval mean path")

    if errs:
        for e in errs:
            print("FAIL: " + e)
        return 1
    print("test_ball_vae_contract: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
