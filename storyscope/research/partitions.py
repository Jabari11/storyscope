"""Documentary split reconstruction; never certify unseen-model membership."""

from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from storyscope.research.artifacts import REPO_ROOT, fingerprint
from storyscope.utils.feature_encoder import build_groups, filter_matched_prompts


def reconstruct_partitions(raw: pd.DataFrame, development_ids=()) -> tuple[pd.DataFrame, dict]:
    """Run the released title filter and first GroupKFold split on row positions.

    This proves the behavior of the current code/environment. It does not prove
    that the supplied weights were fitted on those inferred training positions.
    """
    identity = raw[["prompt_id", "source", "story_title"]].reset_index(drop=True).copy()
    if identity.duplicated(["prompt_id", "source"]).any():
        raise ValueError("Partition reconstruction requires unique prompt/source identities")
    frame = identity.rename(columns={"source": "author"}).copy()
    frame["_row_position"] = np.arange(len(frame))
    authors = sorted(frame.author.unique())
    matched = filter_matched_prompts(frame, authors)
    groups = build_groups(matched)
    identity["candidate_partition"] = "excluded_by_title_filter"
    status = "reconstructed_candidate"
    if len(np.unique(groups)) < 5:
        identity["candidate_partition"] = "not_reconstructed"
        status = "unavailable_fewer_than_five_title_groups"
    else:
        train, test = next(GroupKFold(n_splits=5).split(np.zeros(len(matched)), groups=groups))
        identity.loc[matched.iloc[train]._row_position.to_numpy(), "candidate_partition"] = "candidate_train"
        identity.loc[matched.iloc[test]._row_position.to_numpy(), "candidate_partition"] = "candidate_test"
    identity["feature_discovery_prompt"] = identity.prompt_id.isin(set(development_ids))
    # Original paper partitions and the retrained weights' memberships differ.
    identity["published_partition"] = np.where(identity.feature_discovery_prompt, "dev", "unknown")
    identity["verified_model_membership"] = "unknown"
    diagnostics = {
        "status": status,
        "membership_evidence": "candidate reconstruction only; not a saved training-membership manifest",
        "grouping": "story_title, preserving the original trainer even when titles span prompt IDs",
        "matching_filter": "titles present for every observed source",
        "fold": "first split from GroupKFold(n_splits=5); not five-fold evaluation",
        "sklearn_version": version("scikit-learn"),
        "source_order": authors,
        "row_order": "order of the supplied raw-vector table; source metadata does not enter model features",
        "partition_counts": identity.candidate_partition.value_counts().astype(int).to_dict(),
        "partition_prompt_counts": identity.groupby("candidate_partition").prompt_id.nunique().astype(int).to_dict(),
        "title_collisions_across_prompts": int(identity.groupby("story_title").prompt_id.nunique().gt(1).sum()),
        "discovery_counts_by_candidate_partition": identity.loc[identity.feature_discovery_prompt].candidate_partition.value_counts().astype(int).to_dict(),
        "trainer": fingerprint(REPO_ROOT / "storyscope/6_classification/train_classifier.py"),
        "group_helpers": fingerprint(REPO_ROOT / "storyscope/utils/feature_encoder.py"),
        "verified_held_out_rows": 0,
        "published_test_membership_establishes_unseen_retrained_model_membership": False,
    }
    if status == "reconstructed_candidate":
        tr = set(identity.loc[identity.candidate_partition.eq("candidate_train"), "prompt_id"])
        te = set(identity.loc[identity.candidate_partition.eq("candidate_test"), "prompt_id"])
        diagnostics["candidate_train_test_prompt_overlap"] = len(tr & te)
        if tr & te:
            raise ValueError("Unexpected prompt leakage in the reconstructed split")
    return identity, diagnostics


def evaluation_cohorts(partitions: pd.DataFrame) -> list[tuple[str, np.ndarray, str]]:
    cohorts = [("all_reference", np.ones(len(partitions), dtype=bool), "mixed_or_unknown")]
    for name in ("candidate_train", "candidate_test", "excluded_by_title_filter"):
        mask = partitions.candidate_partition.eq(name).to_numpy()
        if mask.any():
            evidence = "reconstructed_candidate" if name.startswith("candidate_") else "unknown"
            cohorts.append((name, mask, evidence))
    for name, mask in (("feature_discovery", partitions.feature_discovery_prompt.to_numpy()),
                       ("outside_discovery", ~partitions.feature_discovery_prompt.to_numpy())):
        if mask.any():
            cohorts.append((name, mask, "mixed_or_unknown"))
    return cohorts
