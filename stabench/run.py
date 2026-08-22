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

ICLR real-data experiments (docs/iclr_experiment_plan.md)
  spice-population                B4: SPICE near-singular mass vs MD17 (§17)
  spice-energy-force              B1-B3: energy vs force near Sigma (§14-16)
  pcam                            C: PatchCamelyon orientation canon. (§18)
  jetclass                        D: JetClass permutation canon. (§19)
  artifacts                       regenerate every paper figure/table from
                                  stored results (no model re-runs)
  final-report                    write reports/iclr_realdata_results.md
  results-digest                  write RESULTS_ICLR.md (all results + summary)
  validate-results                check reports trace to stored raw results
  seed-aggregate                  aggregate learned results across seeds (§13)
  active-strata                   cross-domain active-strata table (§21)
  final-figures                   main-paper figures (§23-§25)
  final-deliverables              §29 reports + LaTeX tables
  waymo-check                     verify Waymo licence/auth + unprojection
  waymo-cache --segments N        build the Waymo object-crop cache
  waymo-population                A1: Waymo near-singular mass (§5)
  waymo-sensitivity               A2: degeneracy-conditioned sensitivity (§6)
  waymo-temporal                  A3: natural temporal tearing (§7)
  waymo-retrieval                 A4: same-object retrieval (§8)
  waymo-intervention              A5: within-track occlusion intervention (§9)
  waymo-class-comparison          vehicle vs pedestrian strata (§6-§8)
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
    p.add_argument("--final", action="store_true",
                   help="mark this run as producing paper artifacts; refuses to "
                        "start from a dirty working tree")
    p.add_argument("--allow-dirty", action="store_true",
                   help="development escape hatch: permit a dirty tree. The run "
                        "is then recorded as NOT final and must not be used for "
                        "paper artifacts.")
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
    prep.add_argument("--dataset", required=True,
                      choices=["modelnet40", "md17", "spice"])
    prep.add_argument("--molecule", default="aspirin")

    sp = sub.add_parser("spice-population"); _common(sp)
    sp.add_argument("--per-subset-cap", type=int, default=1200)
    sp.add_argument("--max-conformers", type=int, default=8)
    sp.add_argument("--max-molecules", type=int, default=None)

    se = sub.add_parser("spice-energy-force"); _common(se)
    se.add_argument("--train-molecules", type=int, default=300)
    se.add_argument("--test-molecules", type=int, default=80)
    se.add_argument("--max-conformers", type=int, default=40)
    se.add_argument("--min-conformers", type=int, default=40)
    se.add_argument("--scope", default="transfer", choices=["transfer", "pes"],
                    help="'transfer': molecule-level split across many "
                         "molecules. 'pes': within-molecule PES diagnostic on a "
                         "few conformer-dense molecules (tractable at small "
                         "compute; conformer-level split, stated as such)")
    se.add_argument("--steps", type=int, default=2500)
    se.add_argument("--grid-size", type=int, default=8)
    se.add_argument("--methods", default=None,
                    help="comma-separated subset of methods to run")

    pc = sub.add_parser("pcam"); _common(pc)
    pc.add_argument("--n-train", type=int, default=40000)
    pc.add_argument("--n-test", type=int, default=12000)
    pc.add_argument("--steps", type=int, default=2000)
    pc.add_argument("--methods", default=None)

    jc = sub.add_parser("jetclass"); _common(jc)
    jc.add_argument("--n-jets", type=int, default=40000)
    jc.add_argument("--n-particles", type=int, default=32)
    jc.add_argument("--steps", type=int, default=1500)
    jc.add_argument("--methods", default=None)

    ar = sub.add_parser("artifacts"); _common(ar)
    ar.add_argument("--report-dir", default="reports/artifacts")

    fd = sub.add_parser("final-deliverables"); _common(fd)
    fd.add_argument("--report-dir", default="reports")
    fd.add_argument("--table-dir", default="tables")

    pf = sub.add_parser("paper-figures"); _common(pf)
    pf.add_argument("--main-dir", default="artifacts/iclr_main")
    pf.add_argument("--appendix-dir", default="artifacts/iclr_appendix")

    ftb = sub.add_parser("final-tables"); _common(ftb)
    ftb.add_argument("--report-dir", default="reports")
    ftb.add_argument("--table-dir", default="tables")

    ff = sub.add_parser("final-figures"); _common(ff)
    ff.add_argument("--main-dir", default="artifacts/iclr_main")
    ff.add_argument("--appendix-dir", default="artifacts/iclr_appendix")

    ast = sub.add_parser("active-strata"); _common(ast)
    ast.add_argument("--path", default="reports/active_strata.md")

    sa = sub.add_parser("seed-aggregate"); _common(sa)
    sa.add_argument("--report-dir", default="reports")
    sa.add_argument("--include-nonfinal", action="store_true",
                    help="also aggregate runs not marked --final")

    vr = sub.add_parser("validate-results"); _common(vr)
    vr.add_argument("--require-final", action="store_true",
                    help="also require every source run to be marked --final "
                         "and produced from a clean tree")
    vr.add_argument("--strict", action="store_true",
                    help="treat warnings as failures")
    vr.add_argument("--stopping-conditions", action="store_true",
                    help="also report the plan's completion conditions (§28)")

    rd = sub.add_parser("results-digest"); _common(rd)
    rd.add_argument("--path", default="RESULTS_ICLR.md")

    fr = sub.add_parser("final-report"); _common(fr)
    fr.add_argument("--path", default="reports/iclr_realdata_results.md")

    wc = sub.add_parser("waymo-check")
    wc.add_argument("--split", default="validation")
    wc.add_argument("--segment", default=None,
                    help="segment id to validate unprojection on "
                         "(default: the first listed)")

    wb = sub.add_parser("waymo-cache")
    wb.add_argument("--split", default="validation")
    wb.add_argument("--segments", type=int, default=None,
                    help="number of segments to cache (default: all)")
    wb.add_argument("--min-points", type=int, default=5)
    wb.add_argument("--keep-parquet", action="store_true")
    wb.add_argument("--workers", type=int, default=10)
    wb.add_argument("--types", default="VEHICLE",
                    help="comma-separated object classes to cache, e.g. "
                         "VEHICLE or PEDESTRIAN. Each class gets its own cache "
                         "directory so vehicle and pedestrian analyses stay "
                         "separable while sharing the pipeline.")

    def _cat(pp):
        pp.add_argument("--category", default="vehicle",
                        choices=["vehicle", "pedestrian"],
                        help="which cached object class to analyse; both use "
                             "the identical pipeline, so the comparison is a "
                             "natural control holding everything but class fixed")

    wp = sub.add_parser("waymo-population"); _common(wp); _cat(wp)
    wp.add_argument("--n-points", type=int, default=256)
    wp.add_argument("--min-points", type=int, default=1)
    wp.add_argument("--max-observations", type=int, default=None)

    ws = sub.add_parser("waymo-sensitivity"); _common(ws); _cat(ws)
    ws.add_argument("--n-points", type=int, default=256)
    ws.add_argument("--min-points", type=int, default=10)
    ws.add_argument("--max-observations", type=int, default=6000)
    ws.add_argument("--restarts", type=int, default=16)

    wt = sub.add_parser("waymo-temporal"); _common(wt); _cat(wt)
    wt.add_argument("--n-points", type=int, default=256)
    wt.add_argument("--min-points", type=int, default=10)
    wt.add_argument("--min-track-length", type=int, default=20)
    wt.add_argument("--max-tracks", type=int, default=None)
    wt.add_argument("--case-studies", type=int, default=8)

    wr = sub.add_parser("waymo-retrieval"); _common(wr)
    wr.add_argument("--n-points", type=int, default=256)
    wr.add_argument("--min-points", type=int, default=20)
    wr.add_argument("--min-track-length", type=int, default=12)
    wr.add_argument("--min-gap", type=int, default=10)
    wr.add_argument("--steps", type=int, default=1200)
    wr.add_argument("--batch", type=int, default=48)
    wr.add_argument("--methods", default=None)

    wc2 = sub.add_parser("waymo-class-comparison"); _common(wc2)
    wc2.add_argument("--max-observations", type=int, default=None)

    wi = sub.add_parser("waymo-intervention"); _common(wi)
    wi.add_argument("--n-paths", type=int, default=8)
    wi.add_argument("--min-points", type=int, default=800)
    wi.add_argument("--n-points", type=int, default=256)
    wi.add_argument("--restarts", type=int, default=8)

    cal = sub.add_parser("calibrate")
    cal.add_argument("--group", default="SO3")
    _common(cal)

    sub.add_parser("list")

    args = parser.parse_args(argv)
    from . import experiments as X

    def _cache_for(cat):
        import os
        return os.path.join(os.environ.get("STABENCH_DATA", "data"), "cache",
                            f"waymo-2.0.1-validation-{cat}")

    if args.cmd == "list":
        print(__doc__)
        return
    if args.cmd == "prepare":
        from .datasets.real import prepare_modelnet40, prepare_md17
        if args.dataset == "spice":
            from .datasets.spice import build_index, prepare_spice
            print("Present at:", prepare_spice())
            idx = build_index()
            print(f"{idx['n_molecules']} molecules / {idx['n_conformers']} conformers")
            return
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

    if args.cmd == "waymo-check":
        import json
        from .datasets import waymo
        acc = waymo.check_access(args.split)
        print(json.dumps(acc, indent=2))
        if not acc["ok"]:
            raise SystemExit("Waymo access unavailable -- see the hint above.")
        seg = args.segment or waymo.list_segments(args.split)[0]
        print(f"Validating range-image unprojection on segment {seg} ...")
        paths = waymo.download_segment(seg, split=args.split)
        print(json.dumps(waymo.verify_extraction(paths), indent=2))
        return
    if args.cmd == "waymo-cache":
        from .datasets import waymo
        name_to_id = {v: k for k, v in waymo.TYPE_NAMES.items()}
        try:
            types = tuple(name_to_id[t.strip().upper()]
                          for t in args.types.split(","))
        except KeyError as e:
            raise SystemExit(f"unknown object type {e}; choose from "
                             f"{sorted(name_to_id)}")
        store, meta = waymo.build_cache(
            split=args.split, n_segments=args.segments, types=types,
            min_points=args.min_points, keep_parquet=args.keep_parquet,
            workers=args.workers)
        print(f"cached -> {store.cache_dir}")
        print(f"observations: {meta['index_summary']}")
        return

    kw = dict(seed=args.seed, device=args.device, out_root=args.out_root,
              quick=args.quick, final=getattr(args, "final", False),
              allow_dirty=getattr(args, "allow_dirty", False))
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
    elif args.cmd == "waymo-population":
        kw["cache_dir"] = _cache_for(args.category)
        kw["category"] = args.category
        X.waymo_population.run(n_points=args.n_points,
                               min_points=args.min_points,
                               max_observations=args.max_observations, **kw)
    elif args.cmd == "waymo-sensitivity":
        kw["cache_dir"] = _cache_for(args.category)
        kw["category"] = args.category
        X.waymo_sensitivity.run(n_points=args.n_points,
                                min_points=args.min_points,
                                max_observations=args.max_observations,
                                restarts=args.restarts, **kw)
    elif args.cmd == "waymo-temporal":
        kw["cache_dir"] = _cache_for(args.category)
        kw["category"] = args.category
        X.waymo_temporal.run(n_points=args.n_points, min_points=args.min_points,
                             min_track_length=args.min_track_length,
                             max_tracks=args.max_tracks,
                             n_case_studies=args.case_studies, **kw)
    elif args.cmd == "spice-energy-force":
        X.spice_energy_force.run(
            n_train_molecules=args.train_molecules,
            n_test_molecules=args.test_molecules,
            max_conformers_per_molecule=args.max_conformers,
            min_conformers=args.min_conformers, scope=args.scope,
            steps=args.steps, grid_size=args.grid_size,
            methods=(args.methods.split(",") if args.methods else None), **kw)
    elif args.cmd == "waymo-retrieval":
        X.waymo_retrieval.run(
            n_points=args.n_points, min_points=args.min_points,
            min_track_length=args.min_track_length, min_gap=args.min_gap,
            steps=args.steps, batch=args.batch,
            methods=(args.methods.split(",") if args.methods else None), **kw)
    elif args.cmd == "final-deliverables":
        X.final_deliverables.build(out_root=args.out_root,
                                   report_dir=args.report_dir,
                                   table_dir=args.table_dir)
    elif args.cmd == "paper-figures":
        X.paper_figures.build(out_root=args.out_root, main_dir=args.main_dir,
                              appendix_dir=args.appendix_dir)
    elif args.cmd == "final-tables":
        X.final_tables.build(out_root=args.out_root,
                             report_dir=args.report_dir,
                             table_dir=args.table_dir)
    elif args.cmd == "final-figures":
        X.final_figures.build(out_root=args.out_root, main_dir=args.main_dir,
                              appendix_dir=args.appendix_dir)
    elif args.cmd == "active-strata":
        X.active_strata.build(out_root=args.out_root, path=args.path)
    elif args.cmd == "seed-aggregate":
        X.seed_aggregate.build(out_root=args.out_root,
                               report_dir=args.report_dir,
                               require_final=not args.include_nonfinal)
    elif args.cmd == "validate-results":
        X.validate_results.build(out_root=args.out_root,
                                 require_final=args.require_final,
                                 strict=args.strict,
                                 stopping=args.stopping_conditions)
    elif args.cmd == "results-digest":
        X.results_digest.build(out_root=args.out_root, path=args.path)
    elif args.cmd == "final-report":
        X.final_report.build(out_root=args.out_root, path=args.path)
    elif args.cmd == "waymo-class-comparison":
        X.waymo_class_comparison.run(max_observations=args.max_observations, **kw)
    elif args.cmd == "waymo-intervention":
        X.waymo_intervention.run(n_paths=args.n_paths,
                                 min_points=args.min_points,
                                 n_points=args.n_points,
                                 restarts=args.restarts, **kw)
    elif args.cmd == "pcam":
        X.pcam.run(n_train=args.n_train, n_test=args.n_test, steps=args.steps,
                   methods=(args.methods.split(",") if args.methods else None),
                   **kw)
    elif args.cmd == "jetclass":
        X.jetclass.run(n_jets=args.n_jets, n_particles=args.n_particles,
                       steps=args.steps,
                       methods=(args.methods.split(",") if args.methods else None),
                       **kw)
    elif args.cmd == "artifacts":
        X.paper_artifacts.build(out_root=args.out_root, report_dir=args.report_dir)
    elif args.cmd == "spice-population":
        X.spice_population.run(per_subset_cap=args.per_subset_cap,
                               max_conformers_per_molecule=args.max_conformers,
                               max_molecules=args.max_molecules, **kw)


if __name__ == "__main__":
    main()
