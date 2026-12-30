"""Command line interface.

Runs are launched as ``cirrus train --config configs/tiny.yaml`` rather than
by editing constants in a script. Anything you can express as a flag is
something you can put in an experiment log.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from cirrus.config import Config


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the requested command."""
    parser = argparse.ArgumentParser(prog="cirrus")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train a model")
    train_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tiny.yaml"),
        help="path to the run config",
    )
    train_parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "mps", "cuda"],
        help="override device autodetection",
    )
    train_parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="where to write the final checkpoint",
    )

    subparsers.add_parser("device", help="report the detected device")

    ingest_parser = subparsers.add_parser(
        "ingest", help="download an ERA5 subset to a zarr store (local or S3)"
    )
    ingest_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/era5_5625.yaml"),
        help="path to the ingest spec",
    )
    ingest_parser.add_argument(
        "--output",
        default=None,
        help="override the spec's output, e.g. s3://my-bucket/era5.zarr",
    )
    ingest_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the spec against the source and report size; download nothing",
    )

    stats_parser = subparsers.add_parser(
        "stats", help="compute normalisation statistics over the training period"
    )
    stats_parser.add_argument(
        "--data", type=Path, default=Path("configs/data/era5_5625.yaml")
    )
    stats_parser.add_argument(
        "--splits", type=Path, default=Path("configs/data/splits.yaml")
    )
    stats_parser.add_argument(
        "--normalise", type=Path, default=Path("configs/data/normalise.yaml")
    )

    sample_parser = subparsers.add_parser("sample", help="inspect one training sample")
    sample_parser.add_argument(
        "--split", default="train", choices=["train", "val", "test"]
    )
    sample_parser.add_argument("--index", type=int, default=0)
    sample_parser.add_argument(
        "--data", type=Path, default=Path("configs/data/era5_5625.yaml")
    )
    sample_parser.add_argument(
        "--splits", type=Path, default=Path("configs/data/splits.yaml")
    )
    sample_parser.add_argument(
        "--window", type=Path, default=Path("configs/data/windows.yaml")
    )
    sample_parser.add_argument(
        "--normalise", type=Path, default=Path("configs/data/normalise.yaml")
    )

    pre = subparsers.add_parser("pretrain", help="masked-autoencoder pretraining")
    pre.add_argument("--config", type=Path, default=Path("configs/train/pretrain.yaml"))
    pre.add_argument("--model", type=Path, default=Path("configs/model/mae_small.yaml"))
    pre.add_argument(
        "--objective", type=Path, default=Path("configs/train/mae_objective.yaml")
    )
    pre.add_argument("--data", type=Path, default=Path("configs/data/era5_5625.yaml"))
    pre.add_argument("--resume", type=Path, default=None)
    pre.add_argument("--epochs", type=int, default=None, help="override the config")
    pre.add_argument(
        "--max-steps", type=int, default=None, help="steps per epoch; 0 means all"
    )

    insp = subparsers.add_parser(
        "inspect", help="score a checkpoint per variable and plot reconstructions"
    )
    insp.add_argument("--checkpoint", type=Path, default=Path("runs/mae_small/best.pt"))
    insp.add_argument(
        "--channels",
        default="2m_temperature,total_precipitation_6hr,geopotential_500",
        help="comma-separated variables to plot",
    )
    insp.add_argument(
        "--out", type=Path, default=Path("runs/mae_small/reconstruction.png")
    )
    insp.add_argument("--batches", type=int, default=20)
    insp.add_argument("--split", default="val", choices=["train", "val", "test"])
    insp.add_argument("--sample", type=int, default=0)
    insp.add_argument(
        "--amplitude-variable",
        default="total_precipitation_6hr",
        help="variable for the tail-amplitude comparison",
    )

    thr = subparsers.add_parser(
        "thresholds", help="per-cell exceedance thresholds for precipitation"
    )
    thr.add_argument("--data", type=Path, default=Path("configs/data/era5_5625.yaml"))
    thr.add_argument("--splits", type=Path, default=Path("configs/data/splits.yaml"))
    thr.add_argument(
        "--config", type=Path, default=Path("configs/data/thresholds.yaml")
    )
    thr.add_argument(
        "--rate", type=float, default=None, help="override the exceedance rate"
    )
    thr.add_argument("--out", type=Path, default=None, help="override the output path")

    fine = subparsers.add_parser(
        "finetune", help="train a precipitation head on the frozen backbone"
    )
    fine.add_argument(
        "--config", type=Path, default=Path("configs/train/finetune.yaml")
    )
    fine.add_argument("--data", type=Path, default=Path("configs/data/era5_5625.yaml"))
    fine.add_argument(
        "--objective", default=None, choices=["mse", "l1", "crps", "twcrps"]
    )
    fine.add_argument("--epochs", type=int, default=None)
    fine.add_argument("--max-steps", type=int, default=None)
    fine.add_argument(
        "--thresholds", type=Path, default=None, help="override the thresholds file"
    )
    fine.add_argument(
        "--tag", default=None, help="suffix for the run directory, e.g. _p90"
    )
    fine.add_argument("--seed", type=int, default=None, help="override the run seed")

    comp = subparsers.add_parser(
        "compare", help="score every trained arm on common metrics"
    )
    comp.add_argument("--runs", type=Path, default=Path("runs"))
    comp.add_argument("--split", default="val", choices=["train", "val", "test"])
    comp.add_argument("--batches", type=int, default=40)
    comp.add_argument("--out", type=Path, default=Path("runs/comparison.json"))
    comp.add_argument("--workers", type=int, default=4)

    fig = subparsers.add_parser("figure", help="render the objective comparison figure")
    fig.add_argument("--runs", type=Path, default=Path("runs"))
    fig.add_argument("--out", type=Path, default=Path("docs/objective_comparison.png"))
    fig.add_argument("--split", default="val", choices=["train", "val", "test"])
    fig.add_argument("--search-batches", type=int, default=20)
    fig.add_argument("--seed", type=int, default=0, dest="figure_seed")

    ret = subparsers.add_parser(
        "returnlevels", help="GPD return levels on the held-out test years"
    )
    ret.add_argument("--runs", type=Path, default=Path("runs"))
    ret.add_argument("--draws", type=int, default=4)
    ret.add_argument("--out", type=Path, default=Path("runs/returnlevels.json"))
    ret.add_argument("--stationarity-cells", type=int, default=40)
    ret.add_argument("--workers", type=int, default=4)

    clim = subparsers.add_parser(
        "climatology", help="build the climatological reference distribution"
    )
    clim.add_argument("--data", type=Path, default=Path("configs/data/era5_5625.yaml"))
    clim.add_argument("--splits", type=Path, default=Path("configs/data/splits.yaml"))
    clim.add_argument(
        "--out", type=Path, default=Path("data/stats/climatology_train.npz")
    )

    srv = subparsers.add_parser("serve", help="run the inference API")
    srv.add_argument("--arm", default="twcrps_p90")
    srv.add_argument(
        "--model", type=Path, default=None, help="defaults to serve/<arm>.pt"
    )
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)

    exp = subparsers.add_parser(
        "export", help="export a trained arm to TorchScript and ONNX"
    )
    exp.add_argument("--arm", default="twcrps_p90")
    exp.add_argument("--runs", type=Path, default=Path("runs"))
    exp.add_argument("--out", type=Path, default=Path("serve"))
    exp.add_argument(
        "--onnx", action="store_true", help="also export ONNX (needs the serve extra)"
    )
    exp.add_argument("--quantise", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "device":
        from cirrus.device import device_report, get_device

        print(device_report(get_device()))
        return 0

    if args.command == "ingest":
        # Imported late: keeps `cirrus device` fast and torch-free paths light.
        from cirrus.data.ingest import (
            IngestSpec,
            check_available,
            describe,
            ingest,
            open_source,
        )

        try:
            spec = IngestSpec.from_yaml(args.config)
            if args.output is not None:
                spec = replace(spec, output=args.output)
            source = open_source(spec.source)
            check_available(source, spec)
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        print(describe(source, spec))
        if not args.dry_run:
            ingest(spec, source=source)
        return 0

    if args.command == "stats":
        from cirrus.data.ingest import IngestSpec
        from cirrus.data.normalise import NormaliseSpec, compute_stats
        from cirrus.data.splits import Splits

        try:
            spec = IngestSpec.from_yaml(args.data)
            splits = Splits.from_yaml(args.splits)
            nspec = NormaliseSpec.from_yaml(args.normalise)
            norm = compute_stats(spec.output, spec, splits.train, nspec)
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        path = norm.save(nspec.output)
        print(f"\n{'channel':32s} {'mean':>14s} {'std':>14s}")
        for name, m, s in zip(norm.channels, norm.mean, norm.std, strict=True):
            flag = "  (log)" if name in norm.log_channels else ""
            print(f"{name:32s} {m:14.6g} {s:14.6g}{flag}")
        print(f"\nwritten: {path}")
        return 0

    if args.command == "sample":
        import numpy as np

        from cirrus.data.dataset import ERA5Dataset

        try:
            dataset = ERA5Dataset.from_configs(
                split=args.split,
                data=args.data,
                splits=args.splits,
                window=args.window,
                normalise=args.normalise,
            )
        except (ValueError, FileNotFoundError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 1

        item = dataset[args.index]
        when = np.array(item["time"].numpy()).astype("datetime64[ns]")
        print(f"split:     {args.split} ({len(dataset):,} samples)")
        print(f"sample:    {args.index}, last input step {when}")
        print(f"input:     {tuple(item['input'].shape)}")
        if "target" in item:
            print(f"target:    {tuple(item['target'].shape)}")
        print(f"channels:  {', '.join(dataset.input_channels)}")
        x = item["input"]
        print(
            f"input mean {x.mean():.3f}  std {x.std():.3f}  "
            f"min {x.min():.2f}  max {x.max():.2f}"
        )
        return 0

    if args.command == "serve":
        import uvicorn

        from cirrus.serve.api import create_app, load_state

        model_path = args.model or Path("serve") / f"{args.arm}.pt"
        if not model_path.exists():
            print(
                f"error: {model_path} not found; run 'cirrus export' first",
                file=sys.stderr,
            )
            return 1

        state = load_state(model_path, arm=args.arm)
        print(f"serving {args.arm} on http://{args.host}:{args.port}")
        print(f"interactive docs at http://{args.host}:{args.port}/docs")
        uvicorn.run(create_app(state), host=args.host, port=args.port)
        return 0

    if args.command == "export":
        from cirrus.serve.export import (
            PARAMETER_NAMES,
            ExportReport,
            build_predictor,
            example_input,
            export_onnx,
            export_torchscript,
            measure_latency,
            quantise,
        )

        run_dir = args.runs / f"finetune_{args.arm}"
        if not (run_dir / "best.pt").exists():
            print(f"error: no checkpoint in {run_dir}", file=sys.stderr)
            return 1

        arm_spec, predictor = build_predictor(run_dir)
        example = example_input(predictor)
        outputs = PARAMETER_NAMES[predictor.kind]
        print(f"{args.arm}: {predictor.kind} head, outputs {', '.join(outputs)}")
        print(f"pytorch baseline: {measure_latency(predictor, example) * 1000:.1f} ms")

        reports: list[ExportReport] = [
            export_torchscript(predictor, args.out / f"{args.arm}.pt", example)
        ]
        if args.onnx:
            reports.append(
                export_onnx(predictor, args.out / f"{args.arm}.onnx", example)
            )
        if args.quantise:
            quantised_report = quantise(predictor, example)
            if quantised_report is None:
                print("quantisation: no backend in this PyTorch build, skipped")
            else:
                reports.append(quantised_report)

        print(f"\n{'format':14s} {'max diff':>10s} {'ms/batch':>10s}  status")
        for report in reports:
            status = "ok" if report.is_equivalent else "DIVERGED"
            print(
                f"{report.format:14s} {report.max_difference:10.2e} "
                f"{report.seconds_per_batch * 1000:10.1f}  {status} {report.note}"
            )
        print(f"\nwritten to {args.out}/")
        return 0 if all(r.is_equivalent for r in reports) else 1

    if args.command == "climatology":
        from cirrus.data.ingest import IngestSpec as _IngestSpec
        from cirrus.data.splits import Splits as _Splits
        from cirrus.eval.baselines import build_climatology

        try:
            climatology_spec = _IngestSpec.from_yaml(args.data)
            climatology_splits = _Splits.from_yaml(args.splits)
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        built = build_climatology(
            climatology_spec.output, climatology_spec, climatology_splits.train
        )
        print(
            f"climatology over {built.meta['n_steps']:,} steps, "
            f"{built.meta['n_levels']} quantile levels per cell and month"
        )
        print(f"written: {built.save(args.out)}")
        return 0

    if args.command == "returnlevels":
        from cirrus.eval.returnlevels import evaluate_return_levels

        evaluate_return_levels(
            run_root=args.runs,
            draws=args.draws,
            out_path=args.out,
            stationarity_cells=args.stationarity_cells,
            workers=args.workers,
        )
        return 0

    if args.command == "figure":
        from cirrus.eval.figures import comparison_figure

        comparison_figure(
            run_root=args.runs,
            out_path=args.out,
            split=args.split,
            search_batches=args.search_batches,
            seed=args.figure_seed,
        )
        return 0

    if args.command == "compare":
        from cirrus.eval.compare import compare

        compare(
            run_root=args.runs,
            split=args.split,
            batches=args.batches,
            out_path=args.out,
            workers=args.workers,
        )
        return 0

    if args.command == "finetune":
        from dataclasses import replace as replace_field

        from cirrus.train.finetune import FinetuneSpec, finetune

        try:
            arm = FinetuneSpec.from_yaml(args.config)
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        if args.objective is not None:
            arm = replace_field(arm, objective=args.objective)
        if args.epochs is not None:
            arm = replace_field(arm, epochs=args.epochs)
        if args.max_steps is not None:
            arm = replace_field(arm, max_steps_per_epoch=args.max_steps)
        if args.thresholds is not None:
            arm = replace_field(arm, thresholds=str(args.thresholds))
        if args.tag is not None:
            arm = replace_field(arm, tag=args.tag)
        if args.seed is not None:
            arm = replace_field(arm, seed=args.seed)

        finetune(arm, data_config=args.data)
        return 0

    if args.command == "thresholds":
        from cirrus.data.ingest import IngestSpec
        from cirrus.data.splits import Splits
        from cirrus.data.thresholds import ThresholdSpec, compute_thresholds

        try:
            data_spec = IngestSpec.from_yaml(args.data)
            threshold_spec = ThresholdSpec.from_yaml(args.config)
            if args.rate is not None:
                threshold_spec = replace(threshold_spec, exceedance_rate=args.rate)
            if args.out is not None:
                threshold_spec = replace(threshold_spec, output=str(args.out))
            splits = Splits.from_yaml(args.splits)
            thresholds = compute_thresholds(
                data_spec.output, data_spec, splits.train, threshold_spec
            )
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        print(f"written: {thresholds.save(threshold_spec.output)}")
        return 0

    if args.command == "inspect":
        from cirrus.eval.reconstruction import inspect

        inspect(
            checkpoint=args.checkpoint,
            channels=[c.strip() for c in args.channels.split(",") if c.strip()],
            out_path=args.out,
            batches=args.batches,
            split=args.split,
            sample_index=args.sample,
            amplitude_variable=args.amplitude_variable,
        )
        return 0

    if args.command == "pretrain":
        from cirrus.models.mae import MaeSpec
        from cirrus.models.vit import BackboneSpec
        from cirrus.train.pretrain import PretrainSpec, pretrain

        try:
            # Distinct name: `spec` is bound to an IngestSpec in the branches
            # above, and a function-scoped name carries one type throughout.
            train_spec = PretrainSpec.from_yaml(args.config)
            backbone_spec = BackboneSpec.from_yaml(args.model)
            mae_spec = MaeSpec.from_yaml(args.objective)
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1

        # Named keywords rather than **kwargs: dataclasses.replace cannot be
        # type-checked through an unpacked dict, and a suppression comment
        # would then flip between needed and unused as other things change.
        if args.epochs is not None:
            train_spec = replace(train_spec, epochs=args.epochs)
        if args.max_steps is not None:
            train_spec = replace(train_spec, max_steps_per_epoch=args.max_steps)

        pretrain(train_spec, backbone_spec, mae_spec, args.data, args.resume)
        return 0

    from cirrus.train.loop import train  # imported late: torch is slow to load

    cfg = Config.from_yaml(args.config)
    if args.device is not None:
        cfg = Config(**{**cfg.to_dict(), "device": args.device})

    train(cfg, checkpoint_dir=args.checkpoint_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
