"""
FORTE: Flexible and Portable DataFrame Query Rewriter

An online source-to-source query optimizer that unifies multiple DataFrame
libraries under a shared intermediate representation (DFL).

Usage:
    python forte.py <library> <path> <action> [-d] [-t]

Actions:
    original    - Print original source code
    emit_dfl    - Translate to DFL IR
    emit_opt_dfl - Translate and optimize DFL
    emit_opt_lib - Generate optimized library code
    execute     - Execute optimized code

References:
    CGO 2026: "FORTE: Online DataFrame Query Optimizer"
    https://github.com/SNU-CODElab/FORTE
"""
import ast, argparse, time, logging, sys
from typing import Callable
from pathlib import Path

from Py2DFLTranslator.py2dfl_translator import DFLTranslator
from optimizer.online_optimizer import optimize
from optimizer.online_optimizer import cross_compile

LOGGING_TIME = False
LOGGER = logging.getLogger("FORTE")
LIBRARY = ""
ACTION = ""
PATH = ""

def setup_logging(debug_mode: bool):
    log_level = logging.DEBUG if debug_mode else logging.ERROR
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def logging_time(func: Callable) -> Callable:
    def wrapper(*args, **kwargs):
        start = time.perf_counter_ns()
        result = func(*args, **kwargs)
        end = time.perf_counter_ns()
        if LOGGING_TIME:
            print(f"\033[92mTime spent in {func.__name__}\033[0m: {end - start} ns")
        return result
    return wrapper

##===----------------------------------------------------------------------===##
## $ python forte.py [-h] [-d] [-t] <library> <action> <path>
## -h ::= help
## -d ::= debug mode
## -t ::= print execution time of each module
## library ::= pandas | polars | modin | pd-on-spark
## path ::= <python file path>
## action ::= original | emit_dfl| emit_opt_dfl | emit_opt_lib | execute
##===----------------------------------------------------------------------===##
def read_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract pandas API calls from a given Python file.")
    parser.add_argument('library', type=str, choices=["pandas", "polars", "modin", "pd-on-spark"], help="Framework to optimize (pandas | polars | modin | pd-on-spark)")
    parser.add_argument('path', type=str, help="Path to the Python file")
    parser.add_argument('action', type=str, choices=["original", "emit_dfl", "emit_opt_dfl", "emit_opt_lib", "execute"], help="Emit queries or execute (original | emit_dfl| emit_opt_dfl | emit_opt_lib | execute)")    
    parser.add_argument('-d', '--debug', action='store_true', help="Debug mode")
    parser.add_argument('-t', '--time', action='store_true', help="Logging time spent in each function")
    return parser

@logging_time
def read_src() -> str:
    with open(PATH, 'r') as file:
        src = file.read()
    if(ACTION == "original"):
        print("\n\033[92mOriginal Source Code:\033[0m\n")
        print(src)    
    return src

@logging_time
def translate_to_dfl(src: str):
    dfl = DFLTranslator(LIBRARY).build(ast.parse(src))
    if logging.getLogger().level == logging.DEBUG:
        dfl.show_ops(py_mode="ast")
        dfl.show_unparsed()
    return dfl

@logging_time
def main():
    src = read_src()
    match ACTION:
        case "original":
            print(src)
        case "emit_dfl":
            dfl = translate_to_dfl(src)
            print(dfl)
        case "emit_rewritten":
            dfl = translate_to_dfl(src)
            opt_dfl = optimize(dfl, LIBRARY)
            if logging.getLogger().level == logging.DEBUG:
                opt_dfl.show_ops(py_mode="ast")
                opt_dfl.show_unparsed()
        case "execute":
            dfl = translate_to_dfl(src)
            opt_dfl = optimize(dfl, LIBRARY)
            opt_dfl.execute()

if __name__ == "__main__":
    cli_parser = read_args()
    args = cli_parser.parse_args()
    LOGGING_TIME = args.time
    setup_logging(args.debug)
    ACTION = args.action
    PATH = args.path
    LIBRARY = args.library
    if(not args.path.endswith(".py")):
        cli_parser.print_help()        
    else:
        main()
