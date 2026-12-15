"""FinVouch paper configurations. No inference packages required for replay."""
from dataclasses import dataclass

CONFIGURATIONS = {
    "direct": "Direct",
    "base": "Base",
    "skill": "Skill",
    "react": "ReAct",
    "shared": "ReAct + shared reranker",
    "merged": "ReAct + Merged Reranker",
    "no-router": "w/o Router",
    "no-verifier": "w/o Verifier",
    "full": "Full",
}
BACKBONES = ("Qwen3.5-27B", "Qwen3.8-Flash", "DeepSeek Flash")


@dataclass(frozen=True)
class Experiment:
    name: str
    backbone: str

    @property
    def label(self):
        return CONFIGURATIONS[self.name]

    @property
    def uses_router_engine(self):
        return self.name in ("no-router", "no-verifier", "full")

    @property
    def search_rule(self):
        return {
            "react": "BM25_dense_RRF_top10",
            "shared": "BM25_dense_RRF_shared_reranker_top10",
            "merged": "active_union_BM25_dense_RRF_shared_reranker_top10",
        }.get(self.name)

    @property
    def conditions(self):
        router = self.name in ("full", "no-verifier")
        verifier = self.name in ("full", "no-router")
        return int(router), int(verifier)

    def settings(self):
        router, verifier = self.conditions
        search = self.search_rule is not None
        return dict(paper=self, profile="clean_aligned031",
                    alignment_mode="control" if self.uses_router_engine else "off",
                    independent_review="plain_review", standard_search=search,
                    dynamic_acquisition=bool(router or search), semantic_completion=bool(verifier))

    @property
    def windowed(self):
        # These four DeepSeek controls have separate final-reply window records.
        return self.backbone == "DeepSeek Flash" and self.name in ("base", "skill", "react", "shared")

    @property
    def final_cap(self):
        return None if self.windowed else 1024

    @property
    def output_protocol(self):
        return "explicit_final_label_reply_window_v3" if self.windowed else "explicit_final_label_server_cap_1024"
