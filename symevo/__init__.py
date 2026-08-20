"""SymEvo: rank-conditioned symbolic evolution for optimizer discovery."""

__version__ = "0.1.0"

from .genome import OpCodes, SymEvoGenome
from .vm import SymEvoVM
from .generator import SymEvoGenerator
from .evaluator import CEC2017RealObjective, ProxyEvaluator
from .dead_code import analyze_liveness, simplify_genome, should_evaluate
from .config import SymEvoConfig, gstar_config, quick_config
from .code_generator import CodeGenerator
