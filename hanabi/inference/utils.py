import bilby
import bilby_pipe
import bilby_pipe.data_analysis
import logging
import os
from pathlib import Path

from bilby.gw.likelihood import GravitationalWaveTransient
from .._version import __version__

_dist_marg_lookup_table_filename_template = ".distance_marginalization_lookup_trigger_{}.npz"

class ParameterSuffix(object):
    def __init__(self, sep_char="^"):
        self.sep_char = sep_char

    def __call__(self, trigger_idx):
        return "{}({})".format(self.sep_char, trigger_idx + 1)

def turn_off_forbidden_option(input, forbidden_option, prog):
    # NOTE Only support boolean option
    if getattr(input, forbidden_option, False):
        logger = logging.getLogger(prog)
        logger.info(f"Turning off {forbidden_option}")
        setattr(input, forbidden_option, False)


def write_complete_config_file(parser, args, inputs, prog):
    args_dict = vars(args).copy()
    for key, val in args_dict.items():
        if key == "label":
            continue
        if isinstance(val, str):
            if os.path.isfile(val) or os.path.isdir(val):
                setattr(args, key, os.path.abspath(val))
        if isinstance(val, list):
            if isinstance(val[0], str):
                setattr(args, key, f"[{', '.join(val)}]")
    args.sampler_kwargs = str(inputs.sampler_kwargs)
    parser.write_to_file(
        filename=inputs.complete_ini_file,
        args=args,
        overwrite=False,
        include_description=False,
    )

    logger = logging.getLogger(prog)
    logger.info(f"Complete ini written: {inputs.complete_ini_file}")

# The following code is modified from bilby_pipe.utils
def setup_logger(prog_name, outdir=None, label=None, log_level="INFO"):
    """Setup logging output: call at the start of the script to use

    Parameters
    ----------
    prog_name: str
        Name of the program
    outdir, label: str
        If supplied, write the logging output to outdir/label.log
    log_level: str, optional
        ['debug', 'info', 'warning']
        Either a string from the list above, or an integer as specified
        in https://docs.python.org/2/library/logging.html#logging-levels
    """

    if isinstance(log_level, str):
        try:
            level = getattr(logging, log_level.upper())
        except AttributeError:
            raise ValueError(f"log_level {log_level} not understood")
    else:
        level = int(log_level)

    logger = logging.getLogger(prog_name)
    logger.propagate = False
    logger.setLevel(level)

    streams = [isinstance(h, logging.StreamHandler) for h in logger.handlers]
    if len(streams) == 0 or not all(streams):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(name)s %(levelname)-8s: %(message)s", datefmt="%H:%M"
            )
        )
        stream_handler.setLevel(level)
        logger.addHandler(stream_handler)

    if any([isinstance(h, logging.FileHandler) for h in logger.handlers]) is False:
        if label:
            if outdir:
                bilby_pipe.utils.check_directory_exists_and_if_not_mkdir(outdir)
            else:
                outdir = "."
            log_file = f"{outdir}/{label}.log"
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)-8s: %(message)s", datefmt="%H:%M"
                )
            )

            file_handler.setLevel(level)
            logger.addHandler(file_handler)

    for handler in logger.handlers:
        handler.setLevel(level)

def get_version_information():
    version_file = Path(__file__).parents[1] / ".version"
    try:
        with open(version_file, "r") as f:
            return f.readline().rstrip()
    except FileNotFoundError:
        print("No version information file '.version' found")
        return __version__

def load_run_from_bilby(data_dump_file, trigger_ini_file, result_file=None, **kwargs):
    if result_file is not None:
        result = bilby.result.read_in_result(result_file)
    else:
        result = None
    args, unknown_args = bilby_pipe.utils.parse_args([trigger_ini_file, "--data-dump-file", data_dump_file], bilby_pipe.data_analysis.create_analysis_parser())

    # Override args if given in kwargs
    for k, v in kwargs.items():
        setattr(args, k, v)

    from hanabi.inference.joint_analysis import SingleTriggerDataAnalysisInput
    single_trigger_analysis = SingleTriggerDataAnalysisInput(args, unknown_args)
    likelihood, priors = single_trigger_analysis.get_likelihood_and_priors()

    if result is not None:
        priors = result.priors

    return likelihood, priors, result

# Initialize a logger for hanabi_joint_pipe
setup_logger("hanabi_joint_pipe")
# Initialize a logger for hanabi_joint_analysis
setup_logger("hanabi_joint_analysis")
# Initialize a logger for hanabi_postprocess_result
setup_logger("hanabi_postprocess_result")