"""Deterministic one to one detection evaluation, independent of the detector."""

import numpy as np


def box_iou(a, b):
    a, b = np.array(a), np.array(b)
    overlap = np.prod(
        np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    )
    areas = np.prod(np.maximum(0, a[2:] - a[:2])) + np.prod(
        np.maximum(0, b[2:] - b[:2])
    )
    return float(overlap / max(areas - overlap, 1e-12))


def match(records, threshold=0.5, confidence=0.25, class_aware=True):
    found, total, predictions = [], 0, []
    for record in records:
        truth = record["truth"]
        total += len(truth)
        used = set()
        for pred in sorted(record["predictions"], key=lambda p: -p["confidence"]):
            if pred["confidence"] < confidence:
                continue
            candidates = [
                (box_iou(pred["box"], t["box"]), j)
                for j, t in enumerate(truth)
                if j not in used
                and (not class_aware or pred["tile_type"] == t["tile_type"])
            ]
            best = max(candidates, default=(0, -1))
            ok = best[0] >= threshold
            if ok:
                used.add(best[1])
                found.append((pred, truth[best[1]]))
            predictions.append((pred["confidence"], int(ok)))
    predictions.sort(reverse=True)
    tp = sum(p[1] for p in predictions)
    return (
        dict(
            tp=tp,
            fp=len(predictions) - tp,
            fn=total - tp,
            precision=tp / len(predictions) if predictions else 0.0,
            recall=tp / total if total else 0.0,
        ),
        predictions,
        total,
        found,
    )


def average_precision(records, threshold):
    classes = sorted({t["tile_type"] for r in records for t in r["truth"]})
    aps = {}
    for cls in classes:
        subset = [
            {
                "truth": [t for t in r["truth"] if t["tile_type"] == cls],
                "predictions": [p for p in r["predictions"] if p["tile_type"] == cls],
            }
            for r in records
        ]
        _, predictions, total, _ = match(subset, threshold, 0.001)
        if not predictions:
            aps[cls] = 0.0
            continue
        tp = np.cumsum([p[1] for p in predictions])
        precision = tp / np.arange(1, len(tp) + 1)
        recall = tp / total
        aps[cls] = float(
            np.mean(
                [max(precision[recall >= r], default=0) for r in np.linspace(0, 1, 101)]
            )
        )
    return float(np.mean(list(aps.values()))), aps
