[1mdiff --git a/src/spotit/models.py b/src/spotit/models.py[m
[1mindex b19284c..b582c38 100644[m
[1m--- a/src/spotit/models.py[m
[1m+++ b/src/spotit/models.py[m
[36m@@ -1,6 +1,6 @@[m
 """Small data objects shared by the SpotIt pipeline."""[m
 [m
[31m-from dataclasses import asdict, dataclass[m
[32m+[m[32mfrom dataclasses import dataclass, field[m
 from typing import Any[m
 [m
 import numpy as np[m
[36m@@ -69,8 +69,17 @@[m [mclass DetectionResult:[m
     detections: list[Detection][m
     candidate_count: int[m
     processing_ms: float[m
[32m+[m[32m    stage_ms: dict[str, float] = field(default_factory=dict)[m
[32m+[m
[32m+[m[32m    @property[m
[32m+[m[32m    def class_counts(self) -> dict[str, int]:[m
[32m+[m[32m        counts: dict[str, int] = {}[m
[32m+[m[32m        for detection in self.detections:[m
[32m+[m[32m            counts[detection.label] = counts.get(detection.label, 0) + 1[m
[32m+[m[32m        return counts[m
 [m
     def as_dict(self) -> dict[str, Any]:[m
[31m-        return {"detection_count": len(self.detections), "candidate_count": self.candidate_count,[m
[31m-                "processing_ms": round(self.processing_ms, 2),[m
[32m+[m[32m        return {"detection_count": len(self.detections), "class_counts": self.class_counts,[m
[32m+[m[32m                "candidate_count": self.candidate_count, "processing_ms": round(self.processing_ms, 2),[m
[32m+[m[32m                "stage_ms": {name: round(value, 2) for name, value in self.stage_ms.items()},[m
                 "detections": [item.as_dict() for item in self.detections]}[m
