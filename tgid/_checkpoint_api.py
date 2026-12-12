"""Model operators used by the public checkpoint interfaces."""

from tgid import runtime  # initialize the local numerical backend before unpickling
from tgid.networks.foundation.detector import (
    FoundationDetector as SupervisedGraphBackbone,
)
from tgid.networks.transfer.network import PositionTransferDetector as EpisodeNetwork
from tgid.networks.support.position import Position as SupportContextRelation
from tgid.networks.support.task import SupportTask as LabelledSupportEpisode
from tgid.networks.support.source_factors import (
    FoundationFactors as BackboneFusionWeights,
)
from tgid.networks.support.class_scores import solve_class_scores as solve_class_pair_scores
from tgid.networks.transfer.comparison import (
    static_gate as observe_statistical_reliability,
)
from tgid.networks.transfer.observations import extract as extract_flow_features
from tgid.networks.transfer.observations import (
    make_episode as construct_relation_episode,
)
from tgid.networks.transfer.comparison import held_teacher as heldout_tree_margins
from tgid.networks.transfer.domain import observations as collect_conditional_views
from tgid.networks.transfer.domain import apply as apply_domain_transfer
from tgid.networks.transfer.reliability import predict as apply_pairwise_transfer
from tgid.networks.transfer.relations import fold_graphs as compute_graph_views
from tgid.networks.transfer.reliability import (
    conditional_reliability as estimate_pair_reliability,
)


from tgid.networks.support.statistics import (
    stratified_support_folds as balanced_support_folds,
)
from tgid.networks.transfer.domain import critic_signal as domain_score_ratios


def restore_projection(network, uid):
    state = network.base.foundation.payload["source_projection"]
    if state["uid"] != uid:
        raise ValueError("Incompatible checkpoint projection")
    network.base.foundation.graph.encoder.net[3].linear.load_state_dict(
        state["projection"]
    )
