"""Configuration of the append and joint-reselection evidence methods."""
from dataclasses import dataclass
import json
from pathlib import Path
from .paper import Experiment

PROFILES = ("clean_aligned031_append", "clean_aligned031")
CLEAN_PROFILES = ALL_CLEAN_PROFILES = ALIGNED_PROFILES = R031_PROFILES = PROFILES
EVIDENCE_CAPACITIES = COMPLETE_REQUEST_CAPACITIES = None
CHECKER_MAX_TOKENS = 2048
CHECKER_CAPACITIES = (CHECKER_MAX_TOKENS,)
INDEPENDENT_REVIEW_MODES = ("off", "verified", "plain_review")
POSTCHECK_MODES = {profile: "legacy_prompt" for profile in PROFILES}

@dataclass(frozen=True)
class InferenceVariant:
    paper: Experiment
    profile: str = PROFILES[0]
    evidence_tokens: int | None = None
    complete_request_tokens: int | None = None
    alignment_mode: str = "control"
    independent_review: str = "off"
    checker_tokens: int = CHECKER_MAX_TOKENS
    dynamic_acquisition: bool = True
    semantic_completion: bool = False
    standard_search: bool = False

    def metadata(self):
        metadata = json.loads((Path(__file__).parent / "resources/method.json").read_text())
        metadata.update(configuration=self.paper.label, output_protocol=self.paper.output_protocol,
                        final_max_tokens=self.paper.final_cap,
                        final_reply_window_tokens=1024 if self.paper.windowed else None)
        if self.paper.windowed:
            metadata.update(direct_submission="analysis_draft_requires_final_submission",
                            alignment_final_metadata="consume_final_reply_window")
        metadata.update(profile=self.profile, evidence_tokens=self.evidence_tokens,
                        complete_request_tokens=self.complete_request_tokens,
                        alignment_mode=self.alignment_mode, independent_review=self.independent_review,
                        dynamic_acquisition=self.dynamic_acquisition)
        if self.semantic_completion:
            metadata["semantic_completion"] = "coordinate_and_linked_delivery_v1"
        metadata["initial_structure_by_R"] = {"0": False, "1": True}
        metadata["dynamic_acquisition_by_R"] = {"0": False, "1": self.dynamic_acquisition}
        metadata["R1_new_source_acquisition"] = self.dynamic_acquisition
        metadata["ablation"] = self.paper.name
        metadata["R_strategy"] = "append" if self.profile.endswith("_append") else "joint"
        metadata["R_progress_policy"] = ("030_new_physical_delta" if self.profile.endswith("_append")
                                         else "active_source_id_set_change")
        metadata["initial_evidence_tokens_by_R"] = {"0": None, "1": None}
        metadata["supplement_reserve_by_R"] = {"0": 0, "1": 0}
        metadata["budget_intervention"] = {"evidence_tokens": self.evidence_tokens,
                                           "complete_request_tokens": self.complete_request_tokens}
        if self.independent_review != "off":
            metadata.update(independent_review_S_conditions=[0, 1], semantic_mode=self.independent_review,
                            postcheck_max_calls_per_slot=1, postcheck_max_tokens=self.checker_tokens,
                            postcheck_review_max_calls_per_slot=1)
        if self.independent_review == "plain_review":
            metadata.update(check_phase="plain_check", review_phase="plain_review",
                            postcheck_review_max_tokens=self.paper.final_cap,
                            postcheck_review_window_tokens=metadata["final_reply_window_tokens"])
        if not self.dynamic_acquisition:
            metadata.update(targeted_reads=False, reranker_enabled=False, R_strategy="disabled",
                            selection="frozen_findver_dense_top10", initial_top_k=10)
        if self.standard_search:
            metadata.update(standard_search=True, ablation=self.paper.name, initial_top_k=10,
                selection=self.paper.search_rule, R_strategy="disabled", dynamic_acquisition_by_R={"0": True},
                initial_structure_by_R={"0": False}, targeted_reads=False, reranker_enabled=self.paper.name != "react",
                semantics="plain_base_agent", retrieval="free_text_search_designated_filing",
                packing="ten_ordinary_original_blocks", max_contexts=10, R1_new_source_acquisition=False,
                initial_admission_policy="frozen_findver_dense_top10", R_progress_policy="model_directed_search",
                protected_reranking=False)
        return metadata

def resolve_variant(profile=PROFILES[0], evidence_tokens=None, *, paper, checker_tokens=CHECKER_MAX_TOKENS,
                    alignment_mode=None, independent_review="off", complete_request_tokens=None,
                    dynamic_acquisition=True, semantic_completion=False, standard_search=False):
    if (profile not in PROFILES or type(checker_tokens) is not int or checker_tokens not in CHECKER_CAPACITIES
            or independent_review not in INDEPENDENT_REVIEW_MODES):
        raise ValueError("unsupported_method_configuration")
    if type(dynamic_acquisition) is not bool:
        raise ValueError("dynamic_acquisition_requires_boolean")
    if evidence_tokens is not None or complete_request_tokens is not None:
        raise ValueError("local_evidence_and_input_quotas_removed")
    alignment_mode = alignment_mode or "control"
    if type(semantic_completion) is not bool or (semantic_completion and alignment_mode == "off"):
        raise ValueError("semantic_completion_requires_S_alignment")
    if standard_search and (profile != "clean_aligned031" or not dynamic_acquisition
                            or alignment_mode != "off" or independent_review != "plain_review"
                            or semantic_completion):
        raise ValueError("standard_search_requires_plain_base_agent")
    if alignment_mode not in ("off", "control", "diagnostic"):
        raise ValueError("invalid_alignment_mode")
    return InferenceVariant(paper, profile, evidence_tokens, complete_request_tokens, alignment_mode,
                            independent_review, checker_tokens, dynamic_acquisition, semantic_completion, standard_search)

def retriever_type(profile=PROFILES[0]):
    if profile not in PROFILES:
        raise ValueError("unsupported_method_configuration")
    from .pipeline.retrieval import RetrieverLite
    return RetrieverLite
