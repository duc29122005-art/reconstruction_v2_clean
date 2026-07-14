from __future__ import annotations


REGION_INDICES_5 = {
    "left_eye": (0,),
    "right_eye": (1,),
    "left_brow": (0,),
    "right_brow": (1,),
    "nose": (2,),
    "mouth": (3, 4),
    "jaw_contour": (3, 4),
    "global_face": (0, 1, 2, 3, 4),
}


def regional_confidence_rows(confidence, visibility, valid, *, calibration_ref: str) -> tuple[dict[str, object], ...]:
    rows = []
    for region, indices in REGION_INDICES_5.items():
        total = len(indices) * confidence.shape[0]
        valid_values = []
        visibility_values = []
        confidence_values = []
        for seq in range(confidence.shape[0]):
            for idx in indices:
                if bool(valid[seq, idx]):
                    valid_values.append(1.0)
                    confidence_values.append(float(confidence[seq, idx]))
                    visibility_values.append(float(visibility[seq, idx]))
                else:
                    valid_values.append(0.0)
        support = int(sum(valid_values))
        landmark_conf = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
        visibility_score = sum(visibility_values) / len(visibility_values) if visibility_values else 0.0
        temporal_stability = 1.0 if support else 0.0
        combined = landmark_conf * visibility_score * temporal_stability
        rows.append(
            {
                "region_name": region,
                "support_count": support,
                "total_count": total,
                "landmark_confidence": round(landmark_conf, 6),
                "visibility_score": round(visibility_score, 6),
                "temporal_stability": round(temporal_stability, 6),
                "valid_pixel_ratio": round(support / max(1, total), 6),
                "combined_confidence": round(combined, 6),
                "scale": [0.0, 1.0],
                "aggregation": "confidence_x_visibility_x_temporal_stability",
                "calibration_ref": calibration_ref,
                "status": "accepted" if combined >= 0.5 else "low_support",
                "failure_reasons": () if combined >= 0.5 else ("QUALITY_REGIONAL_SUPPORT_INSUFFICIENT",),
            }
        )
    return tuple(rows)

