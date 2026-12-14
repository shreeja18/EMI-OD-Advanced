# EMI-OD Research Report Outline

1. Abstract
2. Introduction and problem statement
3. Related work: object detection, uncertainty estimation, information theory
4. Dataset card and split methodology
5. Baseline detector and implementation
6. Predictive entropy and mutual-information formulation
7. Ensemble association and test-time augmentation
8. Experimental design and metrics
9. Results and statistical analysis
10. Qualitative error analysis
11. Limitations and threats to validity
12. Conclusion and future work

## Mandatory scientific caveats
- State that YOLO confidence is not automatically a calibrated probability.
- State that the starter uses a confidence/background proxy distribution.
- Call the score an ensemble disagreement / MI-style proxy unless full class logits
  and a validated probabilistic model are used.
- Do not claim mAP improvement from uncertainty ranking alone.
- Report performance at matched recall or matched review budget.
