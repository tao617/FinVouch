"""Method limits and observational token counts; API owns context capacity."""
from dataclasses import asdict, dataclass
import json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class CandidateRejected(ValueError):
    """A deterministic local preflight failed; no remote retry is implied."""


@dataclass(frozen=True)
class Budget:
    evidence_tokens: int | None = None
    complete_request_tokens: int | None = None
    supplement_reserve: int = 0
    joint_blocks: int = 10
    ever_contexts: int | None = None
    dynamic_margin: int = 0

    def __post_init__(self):
        if self.evidence_tokens is not None or self.complete_request_tokens is not None:
            raise ValueError("local_evidence_and_input_quotas_removed")
        for key, expected in (("supplement_reserve", 0), ("joint_blocks", 10),
                              ("ever_contexts", None), ("dynamic_margin", 0)):
            if getattr(self, key) != expected or (expected is not None and type(getattr(self, key)) is not int):
                raise ValueError("R031_fixed_contract_changed:" + key)

    def initial_cap(self, r):
        if type(r) is not int or r not in (0, 1):
            raise ValueError("R031_explicit_R_required")
        return None

    def metadata(self):
        return {**asdict(self), "evidence_budget_mode": "api_managed_no_local_quota",
                "cumulative_exposure_cap": None, "eviction_releases_active_capacity": True,
                "request_token_counter": "reference_tokenizer_estimate_not_provider_limit"}

    def check_messages(self, tokens, messages, maximum=None):
        # Count the whole request for observations; never gate its length here.
        payload = {"model": "deepseek-flash", "messages": messages, "temperature": 0,
                   "top_p": 1, "thinking": {"type": "disabled"},
                   "stream": False, "response_format": {"type": "json_object"}}
        if maximum is not None:
            payload["max_tokens"] = maximum
        count = tokens.count(canonical(payload))
        return count
