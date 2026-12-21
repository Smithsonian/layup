#
# The `layup orbitfit` subcommand implementation
#
import argparse
import sys
import os
from layup.utilities.cli_utilities import warn_or_remove_file
from layup.utilities.file_access_utils import find_directory_or_exit, find_file_or_exit
from layup_cmdline.layupargumentparser import LayupArgumentParser


def main():
    parser = LayupArgumentParser(
        prog="layup orbitfit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="This would start orbitfit",
    )
    positionals = parser.add_argument_group("Positional arguments")
    positionals.add_argument(
        help="astrometry input file",
        dest="input",
        type=str,
    )
    positionals.add_argument(
        help="input file type [MPC80col, ADES_csv, ADES_psv, ADES_xml, ADES_hdf5]",
        dest="type",
        type=str,
    )

    optional = parser.add_argument_group("Optional arguments")
    optional.add_argument(
        "--ar",
        "--ar-data-path",
        help="Directory path where Assist+Rebound data files were stored when running `layup bootstrap` from the command line.",
        type=str,
        dest="ar_data_file_path",
        required=False,
    )

    optional.add_argument(
        "-c",
        "--conf",
        "--config",
        help="optional configuration file",
        type=str,
        dest="config",
        required=False,
    )
    optional.add_argument(
        "-ch",
        "--chunksize",
        help="number of orbits to be processed at once",
        dest="chunksize",
        type=int,
        default=10000,
        required=False,
    )
    optional.add_argument(
        "-d",
        "--debias",
        action="store_true",
        help="Perform debiasing of the input astrometry based on catalog and epoch.",
        required=False,
        dest="debias",
    )

    optional.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite output file",
        required=False,
    )
    optional.add_argument("-g", "--guess", help="initial guess file", dest="g", required=False)
    optional.add_argument(
        "--fit-epoch",
        help=(
            "Where a fit started from an initial guess (-g) is done. 'auto' (default): "
            "if the guess epoch lies outside the observed arc, fit at the middle "
            "observation, where the fit is well conditioned, and report the result at "
            "the guess epoch when the orbit there fits the observations as well (otherwise at the "
            "arc epoch, as the epoch column states). 'guess': always fit at the guess "
            "epoch. Non-gravitational fits always use 'guess'."
        ),
        dest="fit_epoch",
        choices=["auto", "guess"],
        default="auto",
        required=False,
    )
    optional.add_argument(
        "-i",
        "--iod",
        help="IOD choice: 'auto' or 'gauss'. Auto runs Gauss with BK 5-parameter linear IOD as a fallback for any failed orbitfits",
        dest="iod",
        default="auto",
        required=False,
    )
    optional.add_argument(
        "--engine",
        help=(
            "LM fitter to use after IOD: 'cartesian' (default; classic "
            "barycentric-Cartesian LM) or 'bk_native' (universal "
            "Bernstein-Khushalani fit with energy prior, better-conditioned "
            "for distant short-arc targets and at least as good elsewhere)."
        ),
        dest="engine",
        choices=["cartesian", "bk_native"],
        default="cartesian",
        required=False,
    )
    optional.add_argument(
        "--stem",
        help="output file name stem.",
        dest="stem",
        type=str,
        default="orbitfit_output",
        required=False,
    )

    optional.add_argument(
        "-o",
        "--outfile",
        help="Path to store output and logs.",
        type=str,
        dest="o",
        default="./",
        required=False,
    )
    optional.add_argument(
        "--output_format",
        help="output file format.",
        dest="output_format",
        type=str.lower,
        default="csv",
        required=False,
    )

    optional.add_argument(
        "-n",
        "--num-workers",
        help="Number of CPU workers for parallel processing. -1 (default) decides "
        "automatically: $LAYUP_NUM_WORKERS if set, else 1 when layup is already "
        "running inside another worker process, else the CPUs available to this process.",
        dest="n",
        type=int,
        default=-1,
        required=False,
    )

    optional.add_argument(
        "-pid",
        "--primary-id-column-name",
        help="Column name in input file that contains the primary ID of the object.",
        dest="primary_id_column_name",
        type=str,
        default="provID",
        required=False,
    )

    optional.add_argument(
        "-sf",
        "--separate-flagged",
        help="Split flagged results into a separate output file, so the main output holds only accepted fits. The flagged file is called `output_file_stem` + '_flagged', i.e. 'output_flagged.csv', and carries the same columns as the main output: a fit that converged but was flagged still has its orbit there. Default is False.",
        dest="separate_flagged",
        action="store_true",
        required=False,
    )

    optional.add_argument(
        "-of",
        "--output-orbit-format",
        help="Orbit format for output file. [KEP, CART, COM, BKEP, BCART, BCART_EQ, BCOM]",
        default="BCART_EQ",
        dest="output_orbit_format",
        required=False,
    )

    optional.add_argument(
        "-wd",
        "--weight-data",
        action="store_true",
        help="Apply data weighting based on the observation code, date, catalog and program. ",
        required=False,
        dest="weight_data",
    )

    args = parser.parse_args()

    return execute(args)


def execute(args):
    from layup.orbitfit import orbitfit_cli
    from layup.utilities.bootstrap_utilties.download_utilities import download_files_if_missing
    from layup.utilities.layup_logging import LayupLogger

    layup_logger = LayupLogger(log_directory=args.o, verb="orbitfit")
    logger = layup_logger.get_logger("layup.orbitfit_cmdline")

    logger.info("Starting orbitfit...")

    if args.g and args.i == "gauss":
        args.i = None
    elif args.g and args.i != None:
        logger.error("Cannot provide both an IOD and initial guess file.")
        sys.exit("ERROR: IOD and initial guess file cannot be called together")

    supported_file_formats = ["mpc80col", "ades_csv", "ades_psv", "ades_xml", "ades_hdf5"]
    find_file_or_exit(arg_fn=args.input, argname="positional input")
    if args.ar_data_file_path:
        find_directory_or_exit(args.ar_data_file_path, argname="--a --ar-data-path")
    if (args.type.lower()) not in supported_file_formats:
        logger.error(
            f"Unsupported file type provided, {args.type}. Valid types are: {supported_file_formats}"
        )
        sys.exit(f"Unsupported file type provided, {args.type}. Valid types are: {supported_file_formats}")

    # check orbit format
    supported_orbit_formats = ["BCART", "BCART_EQ", "BCOM", "BKEP", "CART", "COM", "KEP"]
    if args.output_orbit_format not in supported_orbit_formats:
        logger.error(f"Output orbit format must be one of {supported_orbit_formats}")
    # check format of input file
    if args.output_format.lower() == "csv":
        output_file = args.stem + ".csv"
    elif args.output_format.lower() == "hdf5":
        output_file = args.stem + ".h5"
    else:
        logger.error("File format must be 'csv' or 'hdf5'")
        sys.exit("ERROR: File format must be 'csv' or 'hdf5'")

    output_file = os.path.join(args.o, output_file)

    # check for overwriting output file
    warn_or_remove_file(str(output_file), args.force, logger)
    from layup.utilities.layup_configs import LayupConfigs

    if args.g is not None:
        find_file_or_exit(args.g, "-g, --guess")

    if args.config:
        find_file_or_exit(args.config, "-c, --config")
        configs = LayupConfigs(args.config, logger)
    else:
        configs = LayupConfigs(logger=logger)
    # check if bootstrap files are missing, and download if necessary
    download_files_if_missing(configs.auxiliary, args)

    orbitfit_cli(
        input=args.input,
        input_file_format=args.type,
        output_file=output_file,
        output_file_format=args.output_format,
        chunk_size=args.chunksize,
        num_workers=args.n,
        cli_args=args,
        configs=configs,
    )


if __name__ == "__main__":
    main()
