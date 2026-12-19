"""Run: python -m romav2.sfm --help."""

import argparse
import logging
from pathlib import Path

from .pairs import DEFAULT_POSE_TOP_K, discover_images, exhaustive_pairs, read_pairs


def main():
    parser = argparse.ArgumentParser(
        description="RoMaV2 matching and COLMAP reconstruction"
    )
    parser.add_argument(
        "--images", type=Path, required=True, help="Root directory containing images"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New or empty output directory"
    )
    parser.add_argument(
        "--image-glob", default="**/*", help="Image selection glob relative to --images"
    )
    pair_source = parser.add_mutually_exclusive_group()
    pair_source.add_argument(
        "--pairs",
        type=Path,
        help="Pairs file: one image name pair per line; default is exhaustive",
    )
    pair_source.add_argument(
        "--pose-select",
        nargs="?",
        const=DEFAULT_POSE_TOP_K,
        type=int,
        metavar="K",
        help="Use RGB pose priors to select K neighbors per image (default K=20)",
    )
    parser.add_argument(
        "--setting", choices=["turbo", "fast", "base", "precise"], default="fast"
    )
    parser.add_argument("--max-matches", type=int, default=5000)
    parser.add_argument(
        "--cell-size",
        type=float,
        default=1.0,
        help="Pixel cell size for merging observations",
    )
    parser.add_argument("--min-matches", type=int, default=15)
    parser.add_argument("--min-match-score", type=float, default=0.0)
    parser.add_argument("--geometric-max-error", type=float, default=4.0)
    parser.add_argument("--geometric-max-trials", type=int, default=20000)
    parser.add_argument("--geometric-min-inlier-ratio", type=float, default=0.1)
    parser.add_argument(
        "--calibration",
        type=Path,
        help="PINHOLE JSON with original image dimensions and params",
    )
    parser.add_argument(
        "--camera-params",
        nargs=4,
        type=float,
        metavar=("FX", "FY", "CX", "CY"),
        help="Shared COLMAP PINHOLE camera in original-image pixels",
    )
    parser.add_argument(
        "--fix-intrinsics",
        action="store_true",
        help="Keep provided calibration fixed during SfM",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--priors",
        type=Path,
        help="JSON containing per-image intrinsics and OpenCV camera-to-world poses",
    )
    parser.add_argument("--intrinsics-prior", action="store_true")
    parser.add_argument("--pose-prior", action="store_true")
    pose_mode = parser.add_mutually_exclusive_group()
    pose_mode.add_argument(
        "--fix-poses",
        action="store_true",
        help="Triangulate with known poses and fixed calibration; requires --priors and --fix-intrinsics",
    )
    pose_mode.add_argument(
        "--init-from-poses",
        action="store_true",
        help="Initialize calibrated cameras and triangulation from full input poses, then refine with soft priors",
    )
    parser.add_argument(
        "--refine-initial-pose",
        nargs="?",
        const="rotation",
        default=False,
        choices=("rotation", "joint", "landmarks", "graph"),
        help="Refine seed orientation, relative motion, external landmarks, or all poses from the raw match graph",
    )
    parser.add_argument(
        "--joint-prior-ba",
        action="store_true",
        help="Jointly optimize sparse points and poses with fixed PINHOLE calibration and metric pose priors",
    )
    parser.add_argument(
        "--incremental-prior",
        action="store_true",
        help="Grow the map from a metric seed pair with validated pose-only BA before each registration",
    )
    parser.add_argument(
        "--registration-iterations",
        type=int,
        default=5,
        help="Pose-only BA evaluations per candidate; use 0 to validate unrefined candidates",
    )
    parser.add_argument(
        "--pair-verifier",
        choices=("auto", "ransac", "prior_mean", "bounded"),
        default="auto",
    )
    parser.add_argument(
        "--no-stalled-recovery",
        action="store_true",
        help="Disable stalled-map recovery during incremental registration",
    )
    parser.add_argument(
        "--no-post-ba-retry",
        action="store_true",
        help="Skip the final visual retry of missing views on the frozen PriMo map",
    )
    parser.add_argument(
        "--match-seed", type=int, help="Match sampling seed; defaults to --seed"
    )
    parser.add_argument(
        "--early-depth-priors",
        type=Path,
        help="Metric z-depth directory for incremental registration, independent of depth BA",
    )
    parser.add_argument(
        "--early-depth-detail",
        type=Path,
        help="Optional PromptDA maps for unstable weak-ray endpoints with a LiDAR anchor",
    )
    parser.add_argument(
        "--early-depth-mode",
        choices=("seed", "weak", "pnp", "all", "rescue", "coverage"),
        help="Use rescue to defer depth PnP until visual registration stalls, or coverage "
        "(default with raw early depth) to retry a partial or failed RGB map.",
    )
    parser.add_argument(
        "--early-depth-guard",
        action="store_true",
        help="Reject a BA trial that degrades metric transfer across verified matches",
    )
    parser.add_argument("--prior-iterations", type=int, default=3)
    parser.add_argument(
        "--depth-priors",
        type=Path,
        help="Directory of RGB-aligned optical-axis depth maps in metres (IMAGE_NAME.npy). "
        "Enables depth match BA, track depth completion and free-space filtering "
        "with --incremental-prior or --joint-prior-ba.",
    )
    parser.add_argument(
        "--promptda-priors",
        type=Path,
        help="Late PromptDA pose refinement anchored to raw --depth-priors. "
        "Requires --incremental-prior and enables depth seed retry on incomplete RGB maps.",
    )
    parser.add_argument(
        "--depth-ray-weighted",
        action="store_true",
        help="Use propagated RGB and axial depth uncertainties in the metric match BA",
    )
    parser.add_argument(
        "--depth-calibrated",
        action="store_true",
        help="Scale depth into the map frame and weight every depth sample by its "
        "measured relative noise and local depth range (implies ray weighting)",
    )
    parser.add_argument(
        "--depth-frame-scale",
        nargs="?",
        choices=("structure", "all"),
        const="structure",
        help="Bounded per-frame depth scale for points and filtering (structure) "
        "or also pose transfers (all). Implies --depth-calibrated.",
    )
    parser.add_argument(
        "--depth-detail-priors",
        type=Path,
        help="Optional RGB-aligned PromptDA directory. Use raw LiDAR for "
        "--depth-priors. Verifies detail across views for structure BA only "
        "(implies --depth-frame-scale structure unless all is specified).",
    )
    parser.add_argument("--depth-sigma-m", type=float, default=0.05)
    parser.add_argument(
        "--single-camera",
        action="store_true",
        help="Share one camera when estimating intrinsics for a single RGB stream",
    )
    parser.add_argument("--camera-model", choices=["PINHOLE", "SIMPLE_RADIAL"])
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument(
        "--match-cache",
        type=Path,
        help="Shared raw match cache; defaults to OUTPUT/match-cache",
    )
    args = parser.parse_args()
    if args.incremental_prior:
        if args.fix_poses:
            parser.error("--incremental-prior is incompatible with --fix-poses")
        args.init_from_poses = True
    if args.registration_iterations < 0:
        parser.error("--registration-iterations must be non-negative")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        parser.error("--output must be a new or empty directory")
    if (
        args.fix_intrinsics
        and args.camera_params is None
        and not args.intrinsics_prior
        and args.calibration is None
    ):
        parser.error(
            "--fix-intrinsics requires --camera-params, --calibration, or --intrinsics-prior"
        )
    if args.max_matches <= 0:
        parser.error("--max-matches must be positive")
    if (
        args.intrinsics_prior
        or args.pose_prior
        or args.fix_poses
        or args.init_from_poses
        or args.pose_select is not None
    ) and args.priors is None:
        parser.error("Prior flags require --priors")
    if args.pose_select is not None and args.pose_select < 1:
        parser.error("--pose-select requires a positive K")
    if args.refine_initial_pose and not args.init_from_poses:
        parser.error("--refine-initial-pose requires --init-from-poses")
    if args.prior_iterations < 1 or args.num_threads < 1:
        parser.error("Prior iterations and thread count must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    names = discover_images(args.images, args.image_glob)
    pairs = None
    if args.pose_select is None:
        pairs = read_pairs(args.pairs, names) if args.pairs else exhaustive_pairs(names)
    from .colmap import reconstruct
    from .matching import RomaMatcher
    from .priors import load_priors

    priors = load_priors(args.priors, names) if args.priors else None
    from .calibration import load_calibration

    calibration = load_calibration(args.calibration) if args.calibration else None
    matcher = RomaMatcher(
        args.setting,
        args.max_matches,
        args.seed if args.match_seed is None else args.match_seed,
        cache_dir=args.match_cache or args.output / "match-cache",
    )
    summary = reconstruct(
        args.images,
        args.output,
        names,
        pairs,
        matcher,
        cell_size=args.cell_size,
        camera_params=args.camera_params,
        min_matches=args.min_matches,
        fix_intrinsics=args.fix_intrinsics,
        seed=args.seed,
        priors=priors,
        pose_select_k=args.pose_select,
        use_intrinsics_prior=args.intrinsics_prior,
        use_pose_prior=args.pose_prior,
        fix_poses=args.fix_poses,
        init_from_poses=args.init_from_poses,
        incremental_prior=args.incremental_prior,
        registration_iterations=args.registration_iterations,
        pair_verifier=args.pair_verifier,
        recover_stalled=not args.no_stalled_recovery,
        post_ba_retry=not args.no_post_ba_retry,
        refine_initial_pose=args.refine_initial_pose,
        prior_iterations=args.prior_iterations,
        early_depth_priors=args.early_depth_priors,
        early_depth_detail=args.early_depth_detail,
        early_depth_mode=args.early_depth_mode,
        early_depth_guard=args.early_depth_guard,
        depth_priors=args.depth_priors,
        depth_sigma_m=args.depth_sigma_m,
        depth_ray_weighted=args.depth_ray_weighted,
        depth_calibrated=args.depth_calibrated,
        depth_frame_scale=args.depth_frame_scale,
        depth_detail_priors=args.depth_detail_priors,
        promptda_priors=args.promptda_priors,
        joint_prior_ba=args.joint_prior_ba,
        camera_model=args.camera_model,
        single_camera=args.single_camera,
        num_threads=args.num_threads,
        calibration=calibration,
        min_match_score=args.min_match_score,
        geometric_max_error=args.geometric_max_error,
        geometric_max_trials=args.geometric_max_trials,
        geometric_min_inlier_ratio=args.geometric_min_inlier_ratio,
    )
    logging.getLogger(__name__).info("Reconstruction summary: %s", summary)


if __name__ == "__main__":
    main()
