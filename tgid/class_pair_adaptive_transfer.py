"""Class-pair transfer from source-tree, spectral-student and statistical views."""

import numpy as np
import torch
from unittest.mock import patch
from tgid._checkpoint_api import (
    BackboneFusionWeights,
    SupportContextRelation,
    apply_domain_transfer,
    apply_pairwise_transfer,
    balanced_support_folds,
    collect_conditional_views,
    compute_graph_views,
    construct_relation_episode,
    domain_score_ratios,
    estimate_pair_reliability,
    heldout_tree_margins,
    solve_class_pair_scores,
)


class ClassPairAdaptiveTransfer:
    """Class-pair adaptive transfer module estimating pairwise transfer weights from held-out support flows."""

    def __init__(self, backbone, transfer_weights, readout_weights):
        self.backbone = backbone
        self.reliability_mode = "pooled"
        self.backbone_weights = BackboneFusionWeights(*readout_weights[:5])
        self.class_score_weights = readout_weights[None, 5:10]
        self.domain_strength, self.class_pair_strength, self.position_strength = (
            transfer_weights[10:13]
        )

    @torch.no_grad()
    def forward(self, task, reference, record, scope):
        """Return checkpoint-refined pre-MSR probabilities and three-view scores."""
        parent, edges, delta, weights, views = self.pair_observations(
            task, reference, record
        )
        moved = apply_pairwise_transfer(
            parent,
            edges,
            delta,
            weights[self.reliability_mode],
            self.class_pair_strength,
        )
        return self.refine(task, reference, record, scope, moved), views

    @torch.no_grad()
    def pair_observations(self, task, reference, record):
        """Compute support-fold reliability and query margins before choosing a transfer dose."""
        net = self.backbone
        support_labels = np.asarray(task.support_labels)
        np.testing.assert_array_equal(
            record["ids"], np.r_[task.support_row_ids, task.query_row_ids]
        )
        episode = construct_relation_episode(
            net,
            dict(
                record, anchor=torch.as_tensor(reference["query"], dtype=torch.float32)
            ),
            reference,
        )
        edges = episode["edges"].cpu().numpy()
        folds = list(balanced_support_folds(support_labels, task.support_row_ids))
        tree = heldout_tree_margins(net, task, folds, edges)
        observations = collect_conditional_views(net, episode, tree)
        ratios = domain_score_ratios(net.domain["bank"], observations)
        parent = apply_domain_transfer(
            observations, ratios * net.domain_scale, self.domain_strength
        )

        student_codes = net.private.norm(net.private.projection(episode["hidden"]))
        metric = net.private.metric
        diagonal = metric.diagonal.softmax(0).sqrt().cpu().double().numpy()
        subspace = metric.subspace.weight.cpu().double().numpy()
        raw = record["raw"].cpu().double().numpy()
        heldout_views = {
            k: np.empty((len(support_labels), len(edges))) for k in ("source", "formal")
        }
        membership = np.full(len(support_labels), -1)
        for index, (
            train_rows,
            held_rows,
            support_affinity,
            query_affinity,
        ) in enumerate(episode["contexts"]):
            ids = torch.cat((train_rows, held_rows))
            z = student_codes[ids]
            affinity = torch.cat((support_affinity, query_affinity)) + metric.affinity(
                student_codes[train_rows], z
            )
            parts = compute_graph_views(
                z.cpu().double().numpy(),
                raw[ids.cpu().numpy()],
                support_labels[train_rows.cpu().numpy()],
                edges,
                affinity.cpu().double().numpy(),
                diagonal,
                subspace,
            )
            if len(train_rows) < len(support_labels):
                selected = held_rows.cpu().numpy()
                membership[selected] = index
                for key in heldout_views:
                    heldout_views[key][selected] = parts[key]
        if (membership < 0).any():
            raise ValueError("A support flow was omitted from the cross-fit")
        delta, weights = estimate_pair_reliability(
            dict(source=heldout_views["source"], adapted=heldout_views["formal"]),
            dict(source=parts["source"], adapted=parts["formal"]),
            episode["stat_held"].cpu().double().numpy(),
            support_labels,
            edges,
            membership,
        )
        views = np.concatenate((observations["held"], observations["views"]))
        return parent, edges, delta, weights, views

    @torch.no_grad()
    def refine(self, task, reference, record, scope, moved):
        encoded = self.encode_moved(task, reference, scope, moved)
        fine = solve_class_pair_scores(encoded, self.class_score_weights)[0]
        return self.backbone.combine_teacher(
            record["teacher_scores"], fine, record["net_wins"].numpy()
        ).numpy()

    @torch.no_grad()
    def encode_moved(self, task, reference, scope, moved):
        """Encode pairwise-transferred posteriors into class-level scores for pre-MSR fusion."""
        model = self.backbone
        context = SupportContextRelation(*model.position_state, task)
        with context.attach(
            model.base.component, float(self.position_strength)
        ), patch.object(
            model.base, "reference", return_value=dict(reference, query=moved)
        ):
            prepared = model.head.prepare(task, **scope)
            return prepared.for_foundation(self.backbone_weights)
