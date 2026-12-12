"""Temporal graph encoding, relation-conditioned aggregation and class scores."""

from . import runtime
from tgid._checkpoint_api import observe_statistical_reliability, extract_flow_features


class EpisodicFlowRepresentation:
    """Build source class scores and a statistical reference for each support/query episode."""

    def __init__(self, state):
        self.state = state

    def observe(self, task):
        state = self.state
        reference = state.base.reference(
            task.attributes()["x"],
            task.support_labels,
            task.support_row_ids,
            task.query_row_ids,
        )
        teacher, statistics = observe_statistical_reliability(state, task)
        record = extract_flow_features(
            state, task, reference["query"], teacher, statistics
        )
        return reference, record
