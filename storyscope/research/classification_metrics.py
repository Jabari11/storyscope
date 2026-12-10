"""Descriptive evaluation of fixed classifiers, with membership kept explicit."""

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

from storyscope.research.artifacts import ArtifactError
from storyscope.research.classifiers import BINARY_CLASSES, MULTICLASS_CLASSES, class_indices
from storyscope.research.inference import component_interval, intervals


def validate_probabilities(probabilities, class_count):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != class_count:
        raise ArtifactError("Class-score matrix shape mismatch")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ArtifactError("Class scores must be finite and between zero and one")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=2e-6, rtol=0):
        raise ArtifactError("Class scores must sum to one in the declared class order")
    return probabilities


def metrics_from_confusion(confusion):
    """Vectorized point/bootstrap metrics; absent declared classes get F1 zero."""
    confusion = np.asarray(confusion, dtype=float)
    actual = confusion.sum(axis=-1)
    predicted = confusion.sum(axis=-2)
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    total = confusion.sum(axis=(-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.divide(correct, predicted, out=np.zeros_like(correct), where=predicted > 0)
        recall = np.divide(correct, actual, out=np.zeros_like(correct), where=actual > 0)
        f1 = np.divide(2*correct, actual+predicted, out=np.zeros_like(correct), where=(actual+predicted) > 0)
        accuracy = correct.sum(axis=-1)/total
        # Balanced accuracy averages recalls only over observed true classes.
        balanced = recall.sum(axis=-1)/(actual > 0).sum(axis=-1)
    return {"precision": precision, "recall": recall, "f1": f1,
            "accuracy": accuracy, "macro_f1": f1.mean(axis=-1), "balanced_accuracy": balanced}


def reliability_bins(y_human, human_scores, bins=10):
    if bins < 2:
        raise ValueError("Use at least two reliability bins")
    indices = np.minimum((np.asarray(human_scores)*bins).astype(int), bins-1)
    counts = np.bincount(indices, minlength=bins)
    sums = np.bincount(indices, weights=human_scores, minlength=bins)
    positive = np.bincount(indices, weights=y_human, minlength=bins)
    rows = []
    for i,n in enumerate(counts):
        rows.append({"lower": i/bins, "upper": (i+1)/bins, "right_closed": i == bins-1,
                     "n": int(n), "mean_human_score": float(sums[i]/n) if n else None,
                     "observed_human_fraction": float(positive[i]/n) if n else None})
    ece = float(np.abs(sums-positive).sum()/len(human_scores)) if len(human_scores) else None
    return {"bins": rows, "binning": "equal width; [lower, upper), last bin includes 1",
            "expected_calibration_error": ece, "calibration_fitted": False}


def evaluate_scores(y, probabilities, classes, task, prompt_ids, *, bootstrap=None, bins=10, predicted_indices=None):
    """Metrics are descriptive unless independent membership evidence exists.

    Confidence intervals cover count/additive metrics only; AUROC and average
    precision are point estimates. Bootstrapping does not remove training reuse.
    """
    classes = tuple(classes)
    if task not in {"binary", "multiclass"} or classes != (BINARY_CLASSES if task == "binary" else MULTICLASS_CLASSES):
        raise ArtifactError("Task/classes must match the declared upstream class order")
    probabilities = validate_probabilities(probabilities, len(classes))
    y = np.asarray(y)
    prompt_ids = np.asarray(prompt_ids, dtype=np.int64)
    if y.ndim != 1 or len(y) != len(probabilities) or len(y) != len(prompt_ids):
        raise ArtifactError("Target, score, and prompt vectors must align")
    if not np.issubdtype(y.dtype, np.integer) or ((y < 0) | (y >= len(classes))).any():
        raise ArtifactError("Targets must be declared integer class indices")
    if not len(y):
        return {"status": "empty_cohort", "rows": 0}
    human_index = classes.index("human")
    predicted = class_indices(probabilities, task) if predicted_indices is None else np.asarray(predicted_indices)
    if predicted.shape != y.shape or not np.issubdtype(predicted.dtype,np.integer) or ((predicted<0)|(predicted>=len(classes))).any():
        raise ArtifactError("Predicted class indices must align and belong to the declared class order")
    k = len(classes)
    flat = y*k+predicted
    confusion = np.bincount(flat, minlength=k*k).reshape(k,k)
    point = metrics_from_confusion(confusion)
    ph = probabilities[:, human_index]
    yh = (y == human_index).astype(int)
    both = len(np.unique(yh)) == 2
    eps = np.finfo(np.float64).eps
    row_log_loss = -np.log(np.clip(probabilities[np.arange(len(y)), y], eps, 1-eps))
    if task == "binary":
        row_brier = (ph-yh)**2
    else:
        row_brier = np.square(probabilities-np.eye(k)[y]).sum(axis=1)
    metrics = {
        "accuracy": float(point["accuracy"]), "macro_f1": float(point["macro_f1"]),
        "balanced_accuracy": float(point["balanced_accuracy"]),
        "log_loss": float(row_log_loss.mean()),
        "brier": float(row_brier.mean()),
        "brier_convention": "human binary squared error" if task == "binary" else "sum of class-wise squared errors, range 0 to 2",
        "human_one_vs_rest_auroc": float(roc_auc_score(yh,ph)) if both else None,
        "human_one_vs_rest_average_precision": float(average_precision_score(yh,ph)) if both else None,
        "human_prevalence": float(yh.mean()),
        "ranking_metrics_status": "estimated" if both else "undefined_without_both_human_and_other_classes",
    }
    reliability = reliability_bins(yh,ph,bins)
    groups, group_index = np.unique(prompt_ids, return_inverse=True)
    result = {
        "status": "descriptive" if len(groups) >= 30 else "small_sample_descriptive",
        "rows": len(y), "prompt_groups": len(groups), "class_order": list(classes),
        "human_class_index": human_index, "metrics": metrics,
        "confusion_matrix": {"rows": "actual", "columns": "predicted", "counts": confusion.tolist()},
        "per_class": [{"class": name, "n": int(confusion[i].sum()),
                       "precision": float(point["precision"][i]), "recall": float(point["recall"][i]),
                       "f1": float(point["f1"][i])} for i,name in enumerate(classes)],
        "reliability": reliability,
        "macro_f1_convention": "unweighted mean over all declared model classes; absent-class F1 is zero",
        "evaluation_weights": "each selected reference row once; no classifier training weights applied",
        "log_loss_clipping_epsilon": eps,
        "log_loss_convention": "mean negative log of the native true-class score, clipped with float64 epsilon; no score renormalization",
        "confidence_intervals": {},
        "ci_limitation": "pointwise prompt-cluster intervals; do not establish held-out membership or annotation accuracy; AUROC/AP intervals not computed",
    }
    if bootstrap is None or len(groups) < 30:
        result["confidence_interval_status"] = "not_requested" if bootstrap is None else "fewer_than_30_prompt_groups"
        return result
    g = len(groups)
    weights = bootstrap.weights(groups)
    conf_by_group = sparse.coo_matrix((np.ones(len(y)), (group_index,flat)), shape=(g,k*k)).tocsr()
    draws = np.asarray(conf_by_group.T @ weights.T).T.reshape(bootstrap.resamples,k,k)
    cm = metrics_from_confusion(draws)
    totals = draws.sum(axis=(1,2))
    loss_by_group = np.bincount(group_index, weights=row_log_loss, minlength=g)
    brier_by_group = np.bincount(group_index, weights=row_brier, minlength=g)
    for name in ("accuracy", "macro_f1", "balanced_accuracy"):
        result["confidence_intervals"][name] = intervals(cm[name], metrics[name])
    result["confidence_intervals"]["log_loss"] = intervals((weights @ loss_by_group)/totals, metrics["log_loss"])
    result["confidence_intervals"]["brier"] = intervals((weights @ brier_by_group)/totals, metrics["brier"])
    # A bin's n*|mean score - observed fraction| equals |sum(score-y)|.
    # Resampling bin totals therefore handles empty bins without division by zero.
    bi = np.minimum((ph*bins).astype(int), bins-1)
    error_by_group_bin = sparse.coo_matrix((ph-yh,(group_index,bi)),shape=(g,bins)).tocsr()
    binned_errors = np.asarray(error_by_group_bin.T @ weights.T).T
    ece = np.abs(binned_errors).sum(axis=1)/totals
    result["confidence_intervals"]["expected_calibration_error"] = intervals(ece,reliability["expected_calibration_error"])
    pci, rci, fci = (intervals(cm[name],point[name]) for name in ("precision","recall","f1"))
    for i,item in enumerate(result["per_class"]):
        item["confidence_intervals"] = {"precision": component_interval(pci,i), "recall": component_interval(rci,i),
                                         "f1": component_interval(fci,i)}
    result["confidence_interval_status"] = "estimated"
    return result
