"""Command-line entry point: ``python -m stabench.run <command> [options]``.

Commands
--------
  phase0                          audit of the existing experiments
  phase1 --group {SO2,SO3,Cn,Sn}  controlled synthetic Pareto benchmark
  phase1-all                      run phase1 for SO2, SO3, C3, S6
  phase2                          loop / holonomy suite
  phase3                          ModelNet40 point clouds
  phase4                          symmetry-aware pose ambiguity (synthetic)
  phase5 --molecule aspirin       MD17 molecular
  phase6                          temporal consistency (synthetic)
  h5                              H5 mixture-distribution experiment
  scaling                         scaling-law (log-log) fits
  downstream                      downstream task consequence
  prepare --dataset modelnet40    download ModelNet40 (~435 MB)
  prepare --dataset md17 --molecule aspirin   download an MD17 trajectory
  calibrate --group SO3           orbit-solver calibration report
  list                            list available commands
"""
from __future__ import annotations

import argparse

import torch


def _common(p):
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out-root", default="runs")
    p.add_argument("--quick", action="store_true", help="tiny run for smoke-testing")


def main(argv=None):
    parser = argparse.ArgumentParser("stabench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("phase0", "phase2", "phase6", "h5", "h1", "scaling", "downstream",
                 "frontiers"):
        _common(sub.add_parser(name))

    p1 = sub.add_parser("phase1"); _common(p1)
    p1.add_argument("--group", default="SO2")
    _common(sub.add_parser("phase1-all"))

    p3 = sub.add_parser("phase3"); _common(p3)
    p3.add_argument("--max-examples", type=int, default=512)

    p5 = sub.add_parser("phase5"); _common(p5)
    p5.add_argument("--molecule", default="aspirin")

    _common(sub.add_parser("phase4"))

    prep = sub.add_parser("prepare")
    prep.add_argument("--dataset", required=True, choices=["modelnet40", "md17"])
    prep.add_argument("--molecule", default="aspirin")

    cal = sub.add_parser("calibrate")
    cal.add_argument("--group", default="SO3")
    _common(cal)

    sub.add_parser("list")

    args = parser.parse_args(argv)
    from . import experiments as X

    if args.cmd == "list":
        print(__doc__)
        return
    if args.cmd == "prepare":
        from .datasets.real import prepare_modelnet40, prepare_md17
        if args.dataset == "modelnet40":
            print("Prepared at:", prepare_modelnet40())
        elif args.dataset == "md17":
            print("Prepared at:", prepare_md17(args.molecule))
        return
    if args.cmd == "calibrate":
        from .groups import build_group
        from .datasets import so2_cloud, so3_cloud, cyclic_shape, permutation_points
        from .orbit import calibrate
        g = build_group(args.group)
        gen = torch.Generator().manual_seed(args.seed)
        if g.name == "SO2":
            x = so2_cloud(64, 48, 1.0, generator=gen)[0]
        elif g.name == "SO3":
            x = so3_cloud(32, 256, 0.3, 1.0, generator=gen)[0]
        elif g.name.startswith("C"):
            x = cyclic_shape(64, n=g.n, asym=0.4, generator=gen)[0]
        else:
            x = permutation_points(64, n=g.n, gap=0.4, generator=gen)[0]
        print(calibrate(g, x))
        return

    kw = dict(seed=args.seed, device=args.device, out_root=args.out_root, quick=args.quick)
    if args.cmd == "phase0":
        X.phase0_audit.run(**kw)
    elif args.cmd == "phase1":
        X.phase1_synthetic.run(args.group, **kw)
    elif args.cmd == "phase1-all":
        for grp in ("SO2", "SO3", "C3", "S6"):
            X.phase1_synthetic.run(grp, seed=args.seed, device=args.device,
                                   out_root=args.out_root, quick=args.quick)
    elif args.cmd == "phase2":
        X.phase2_loops.run(**kw)
    elif args.cmd == "phase3":
        X.phase3_pointclouds.run(max_examples=args.max_examples, **kw)
    elif args.cmd == "phase4":
        X.phase4_pose.run(**kw)
    elif args.cmd == "phase5":
        X.phase5_molecular.run(molecule=args.molecule, **kw)
    elif args.cmd == "phase6":
        X.phase6_temporal.run(**kw)
    elif args.cmd == "h5":
        X.h5_mixture.run(**kw)
    elif args.cmd == "h1":
        X.h1_envelope.run(**kw)
    elif args.cmd == "scaling":
        X.scaling_laws.run(**kw)
    elif args.cmd == "downstream":
        X.downstream.run(**kw)
    elif args.cmd == "frontiers":
        X.frontiers.run(**kw)


if __name__ == "__main__":
    main()
