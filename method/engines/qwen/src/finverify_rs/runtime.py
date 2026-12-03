"""Runtime assembly for the append and joint-reselection verification agent."""
import threading
from ._engine import controller
from .variants import CHECKER_MAX_TOKENS
_LOCK = threading.RLock()
_RUNTIMES = {}
def load_base():
    return controller
def load_runtime(*, profile="clean_aligned031_append", evidence_tokens=None, r_condition=1,
                 checker_tokens=CHECKER_MAX_TOKENS, alignment_mode="control", independent_review="off",
                 complete_request_tokens=None, dynamic_acquisition=True, semantic_completion=False):
    from .variants import PROFILES
    if profile not in PROFILES:
        raise ValueError("unsupported_agent_configuration")
    from .pipeline.solver import adapt
    from .variants import resolve_variant
    variant = resolve_variant(profile, evidence_tokens, checker_tokens=checker_tokens, alignment_mode=alignment_mode,
                              independent_review=independent_review, complete_request_tokens=complete_request_tokens,
                              dynamic_acquisition=dynamic_acquisition, semantic_completion=semantic_completion)
    key=(profile,r_condition,variant.evidence_tokens,variant.complete_request_tokens,
         variant.alignment_mode,variant.independent_review,variant.checker_tokens,variant.dynamic_acquisition,
         variant.semantic_completion)
    with _LOCK:
        if key not in _RUNTIMES:
            loop=adapt(controller,r=r_condition,evidence_tokens=variant.evidence_tokens,
                       profile=profile,semantic_mode="legacy_prompt",alignment_mode=variant.alignment_mode,
                       checker_tokens=variant.checker_tokens,independent_review=variant.independent_review,
                       complete_request_tokens=variant.complete_request_tokens,
                       dynamic_acquisition=variant.dynamic_acquisition, semantic_completion=variant.semantic_completion)
            loop.inference_config={**variant.metadata(),"r_condition":r_condition,
                "initial_structure":bool(r_condition),
                "new_source_acquisition":bool(r_condition and variant.dynamic_acquisition),
                "initial_evidence_tokens":None, "supplement_reserve":0}
            _RUNTIMES[key]=loop
        return _RUNTIMES[key]
