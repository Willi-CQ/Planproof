# PlanProof ResPlan region classifier v1

These CPU models return the class of a rectangular region supplied by the caller on a PlanProof render of ResPlan. Choose the model using the source rendering process. The default RGB model works with our original semantic palette, the gray head is for an ordinary grayscale conversion and the neutral head supports our uniform-fill preprocessing.

From the repository root, install NumPy and Pillow in a Python environment and run the entry point below. Replace the image and normalized box with your own. The standalone release includes a worked example with an actual input, the complete set of training crops, the fit manifest and pinned dependencies.

```sh
python tools/resplan_roi.py predict --style neutral --model models/resplan-roi-v1/ResPlan-neutral.npz --image plan.png --bbox 100 100 450 650
```

The neutral head identified 55/96 supplied regions on previously unused validation plans, compared with 28/96 for the most frequent training class. All three models are experimental. The geometry-derived reference labels have not been independently reviewed. See the [model card](model-card.md), [evaluation](evaluation.json) and [attribution and licenses](NOTICE.md).

The MIT code grant covers the standalone ROI entry point and feature extractor in this model package. Weights are available under CC BY 4.0. The larger PlanProof repository and datasets have their own terms.
