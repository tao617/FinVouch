"""Shared retrieval prompts, service exceptions and public settings."""
RERANK_INSTRUCTION = "Retrieve financial-report material needed to verify the claim, including potentially supporting or contradicting evidence. Rank relevance to the verification task."
QUERY_PREFIX = "Instruct: Given a financial claim or evidence request, retrieve financial-report passages needed to verify or refute it.\nQuery: "


class ServiceError(RuntimeError):
    pass


class BudgetError(ServiceError):
    pass


class ApiCapacityError(ServiceError):
    """A saved, known API response rejected this request's input/context size."""
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


class StageStopped(BudgetError):
    """Terminal stage guard: no subsequent paid requests may be scheduled."""


class PhysicalGuardError(StageStopped):
    pass


class DispatchGuard:
    def __init__(self, check, commit):
        self.check, self.commit = check, commit

    def __call__(self, attempt):
        # Controlled stubs simulate an entire dispatch, without a global paid ledger.
        self.check(attempt)
        self.commit(attempt)


def public_config(config, *, include_retrieval=True):
    from urllib.parse import urlsplit
    from dataclasses import asdict
    from finverify_rs.models import model_options

    options = model_options(config)
    names = ("MODEL_BASE_URL", "MODEL_NAME")
    endpoints = ("MODEL_BASE_URL",)
    if include_retrieval:
        names += ("SILICONFLOW_BASE_URL", "QWEN_EMBEDDING_MODEL",
                  "QWEN_RERANKER_MODEL", "QWEN_EMBEDDING_DIMENSIONS")
        endpoints += ("SILICONFLOW_BASE_URL",)
    projected = {k: config[k] for k in names}
    for key in endpoints:
        url = urlsplit(projected[key])
        schemes = ("http", "https") if key == "MODEL_BASE_URL" and options.provider == "local" else ("https",)
        if url.scheme not in schemes or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise StageStopped("unsafe_service_identity:" + key)
    if any(key.startswith("MODEL_") and key not in (*names, "MODEL_API_KEY") for key in config):
        projected["model_options"] = asdict(options)
    return projected
