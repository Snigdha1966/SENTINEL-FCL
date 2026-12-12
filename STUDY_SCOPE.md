# Study alignment and limits

The submitted revision-15 paper evaluates a shared drift clock in a controlled
online federated continual-learning setting. Its principal surveillance study
contains 1,620 clean Avenue and ShanghaiTech cases, plus 180 admission and 270
group-sensitivity cases. The ShanghaiTech test clip that duplicated a training
clip was excluded before adaptation, probes and evaluation.

Across six surveillance cohorts, no positive shared-versus-asynchronous-clustered
frame-AUC effect is supported by both corrected tests. On ShanghaiTech,
independent periodic memory has higher descriptive AUC at all three privacy
settings and at every tested group count. The separate supervised cached-feature
comparison on CORe50 reports 64.98% accuracy for periodic prototypes and
24.03% for shared control; these are not native image-model baselines. The
reported EWC check is a limited first-transition diagnostic, not a full
surveillance comparator.

The privacy accounting covers a specified frame-feature transcript under the
stated assumptions. It does not establish person/video-level privacy, and raw
local scores or saliency are outside that protected transcript. Sample-level
feature drift cannot detect every change in the conditional label relation.
The code-only copy omits data and measured evidence, so the reported estimates
cannot be independently recomputed from this folder alone. See the paper and
supplement for definitions, intervals, all comparison cells and limitations.
