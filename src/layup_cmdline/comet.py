#
# The `layup comet` subcommand implementation
#
import argparse
import logging
import sys
import os
from layup_cmdline.layupargumentparser import LayupArgumentParser

logger = logging.getLogger(__name__)


def main():
    parser = LayupArgumentParser(
        prog="layup comet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Determines original orbit for comets: the barycentric orbit where each comet "
            "is 250 au from the barycenter, before it entered the planetary region. "
            "Optional input columns A1, A2, A3 (au/d^2) add a non-gravitational force, with "
            "the g(r) law given by the columns alpha, nm, nn, nk, r0 (all five, or none for "
            "the standard water-ice law). A comet that does not reach 250 au is reported as NaN."
        ),
    )

    positionals = parser.add_argument_group("Positional arguments")
    positionals.add_argument(
        help="input orbit file",
        dest="input",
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
        dest="chunk",
        type=int,
        default=10000,
        required=False,
    )
    optional.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite output file",
    )
    optional.add_argument(
        "-i",
        "--input-type",
        help="input format type of file",
        dest="i",
        type=str.lower,
        default="csv",
        required=False,
    )
    optional.add_argument(
        "--stem",
        help="output file name stem.",
        dest="stem",
        type=str,
        default="comet_output",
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
        "-cf",
        "--code-format",
        action="store_true",
        help="Outputs inv_a0 in units of 10e-6 au, in line with the CODE database",
    )
    args = parser.parse_args()

    return execute(args)


def execute(args):
    from layup.comet import comet_cli
    from layup.utilities.bootstrap_utilties.download_utilities import download_files_if_missing
    from layup.utilities.file_access_utils import find_file_or_exit
    from layup.utilities.layup_configs import LayupConfigs
    from layup.utilities.cli_utilities import warn_or_remove_file
    from layup.utilities.file_access_utils import find_directory_or_exit, find_file_or_exit
    from layup.utilities.layup_logging import LayupLogger

    layup_logger = LayupLogger(log_directory=args.o, verb="comet")
    logger = layup_logger.get_logger("layup.comet_cmdline")

    # check ar directory exists if specified
    if args.ar_data_file_path:
        find_directory_or_exit(args.ar_data_file_path, "-ar, --ar_data_path")

    # check input exists
    find_file_or_exit(args.input, "input")

    # check format of input file
    if args.i.lower() == "csv":
        output_file = args.stem + ".csv"
    elif args.i.lower() == "hdf5":
        output_file = args.stem + ".h5"
    else:
        logger.error("File format must be 'csv' or 'hdf5'")
        sys.exit("ERROR: File format must be 'csv' or 'hdf5'")

    # Check that output directory exists
    find_directory_or_exit(args.o, "-o, --")

    output_file = os.path.join(args.o, output_file)

    # check for overwriting output file
    warn_or_remove_file(str(output_file), args.force, logger)

    # Check that chunk size is a positive integer
    if not isinstance(args.chunk, int) or args.chunk <= 0:
        logger.error("Chunk size must be a positive integer")

    if args.config:
        find_file_or_exit(args.config, "-c, --config")
        configs = LayupConfigs(args.config)
    else:
        configs = LayupConfigs()
    # check if bootstrap files are missing, and download if necessary
    download_files_if_missing(configs.auxiliary, args)

    comet_cli(
        input=args.input,
        output_file=output_file,
        file_format=args.i,
        chunk_size=args.chunk,
        num_workers=args.n,
        cli_args=args,
        aux=configs.auxiliary,
    )


if __name__ == "__main__":
    main()
