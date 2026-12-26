#!/usr/bin/env python3
"""Compile half-block ONNXs to int16 NBGs in parallel using Allwinner ACUITY (pegasus).

Run INSIDE the Allwinner `ubuntu-npu:v2.0.10.2` Docker image (or an extracted chroot of it)
on an x86_64 Linux host, after running export_half_blocks.py.

Environment variables required (or set ACUITY_PATH / VIV_SDK accordingly):
  ACUITY_PATH   e.g. /root/acuity-toolkit-whl-6.30.22/bin
  VIV_SDK       e.g. /root/Vivante_IDE/VivanteIDE5.11.0/cmdtools

Usage:
  python3 acuity_build.py --work-dir /work/exp --out-dir /work/nbg --workers 6 --iterations 8
"""
import argparse
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True, help="directory produced by export_half_blocks.py")
    ap.add_argument("--out-dir", required=True, help="destination for attn_l*.nb and mlp_l*.nb")
    ap.add_argument("--nl", type=int, default=28)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iterations", type=int, default=8, help="calibration batches per half-block")
    ap.add_argument("--target", default="VIP9000NANODI_PLUS_PID0X1000003B")
    args = ap.parse_args()

    work = Path(args.work_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs_root = work / "jobs"
    jobs_root.mkdir(exist_ok=True)

    acuity = os.environ.get("ACUITY_PATH", "/root/acuity-toolkit-whl-6.30.22/bin")
    viv_sdk = os.environ.get("VIV_SDK", "/root/Vivante_IDE/VivanteIDE5.11.0/cmdtools")
    pegasus_py = os.path.join(acuity, "pegasus.py")
    if not os.path.isfile(pegasus_py):
        pegasus_py = "/usr/local/acuity_command_line_tools/pegasus.py"

    env = dict(os.environ)
    env.update({
        "ACUITY_PATH": acuity,
        "VIV_SDK": viv_sdk,
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "VSIMULATOR_SHADER_CORE_COUNT": "1",
        "VSIMULATOR_CONFIG": args.target,
        "OMP_NUM_THREADS": "2",
    })
    peg = ["python3", pegasus_py]

    # discover number of calibration samples from cal_l0
    cal0 = work / "cal_l0"
    n_cal = len(list(cal0.glob("h_*.npy")))
    if n_cal == 0:
        raise RuntimeError(f"no calibration h_*.npy found in {cal0}")
    iters = min(args.iterations, n_cal)

    tasks = []
    for i in range(args.nl):
        tasks.append(("attn_l%d" % i, work / ("onnx_a%d" % i), "h attn_mask", f"{args.seq},1024#{args.seq},{args.seq}", "attn_o", "attn", i))
        tasks.append(("mlp_l%d" % i, work / ("onnx_m%d" % i), "h2", f"{args.seq},1024", "mo", "mlp", i))

    def run_one(t):
        name, onnx_dir, inputs, sizes, outname, kind, li = t
        jd = jobs_root / name
        if jd.exists():
            shutil.rmtree(jd)
        jd.mkdir(parents=True)
        # copy model.onnx + external data into job root; output goes to build_wksp/ (never collides with tensor names)
        for item in Path(onnx_dir).iterdir():
            if item.is_file():
                shutil.copy(item, jd / item.name)
        cal_src = (work / ("cal_l%d" % li)).resolve()
        (jd / "calib").mkdir()
        if kind == "attn":
            for k in range(n_cal):
                os.symlink(str(cal_src / ("h_%03d.npy" % k)), str(jd / "calib" / ("h_%03d.npy" % k)))
                os.symlink(str(cal_src / ("m_%03d.npy" % k)), str(jd / "calib" / ("m_%03d.npy" % k)))
            lines = ["calib/h_%03d.npy calib/m_%03d.npy\n" % (k, k) for k in range(n_cal)]
        else:
            for k in range(n_cal):
                os.symlink(str(cal_src / ("h2_%03d.npy" % k)), str(jd / "calib" / ("h2_%03d.npy" % k)))
            lines = ["calib/h2_%03d.npy\n" % k for k in range(n_cal)]
        (jd / "dataset.txt").write_text("".join(lines))

        def step(args_list, logname):
            with open(jd / logname, "w") as lf:
                return subprocess.run(peg + args_list, env=env, cwd=str(jd), stdout=lf, stderr=subprocess.STDOUT).returncode

        rc = step(["import", "onnx", "--model", "model.onnx", "--inputs", inputs, "--input-size-list", sizes,
                   "--outputs", outname, "--output-model", "m.json", "--output-data", "m.data"], "import.log")
        if rc != 0:
            return (name, "FAIL_import", str(jd / "import.log"))
        rc = step(["generate", "inputmeta", "--model", "m.json", "--input-meta-output", "im.yml"], "meta.log")
        if rc != 0:
            return (name, "FAIL_meta", str(jd / "meta.log"))
        txt = (jd / "im.yml").read_text().replace("category: image", "category: undefined").replace("reverse_channel: true", "reverse_channel: false")
        (jd / "im.yml").write_text(txt)
        rc = step(["quantize", "--model", "m.json", "--model-data", "m.data", "--device", "CPU", "--with-input-meta", "im.yml",
                   "--rebuild", "--model-quantize", "m.quantize", "--quantizer", "dynamic_fixed_point", "--qtype", "int16",
                   "--iterations", str(iters), "--batch-size", "1"], "quant.log")
        if rc != 0:
            return (name, "FAIL_quant", str(jd / "quant.log"))
        rc = step(["export", "ovxlib", "--model", "m.json", "--model-data", "m.data", "--model-quantize", "m.quantize",
                   "--with-input-meta", "im.yml", "--pack-nbg-unify", "--optimize", args.target, "--viv-sdk", viv_sdk,
                   "--dtype", "quantized", "--batch-size", "1", "--output-path", str(jd / "build_wksp" / "out")], "export.log")
        if rc != 0:
            return (name, "FAIL_export", str(jd / "export.log"))
        nb = jd / "build_wksp_nbg_unify" / "network_binary.nb"
        if not nb.is_file():
            # fallback search
            found = list(jd.rglob("network_binary.nb"))
            if not found:
                return (name, "NO_NBG", str(jd / "export.log"))
            nb = found[0]
        shutil.copy(nb, out / (name + ".nb"))
        return (name, "OK", nb.stat().st_size)

    t0 = time.time()
    ok, fails = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one, tasks):
            if r[1] == "OK":
                ok += 1
            else:
                fails.append(r)
            done = ok + len(fails)
            if done % args.workers == 0 or r[1] != "OK":
                print(f"[{done}/{len(tasks)}] ok={ok} fail={len(fails)} last={r} elapsed={time.time()-t0:.0f}s", flush=True)

    if fails:
        print(f"FAILED tasks: {fails}", flush=True)
        raise SystemExit(1)

    ln_src = work / "ln_weights.npz"
    if ln_src.is_file():
        shutil.copy(ln_src, out / "ln_weights.npz")
    for extra in ("official4_fp32.npy",):
        p = work / extra
        if p.is_file():
            shutil.copy(p, out / extra)
    for k in range(4):
        for pre in ("off_emb", "off_m"):
            p = work / f"{pre}{k}.f32"
            if p.is_file():
                shutil.copy(p, out / p.name)

    total_mb = sum(p.stat().st_size for p in out.glob("*.nb")) / 1e6
    print(f"SUCCESS: {ok} NBGs compiled in {time.time()-t0:.0f}s, total NBG size {total_mb:.1f} MB -> {out}", flush=True)


if __name__ == "__main__":
    main()
