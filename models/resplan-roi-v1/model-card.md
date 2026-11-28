# PlanProof ResPlan region classifier

The classifier names a region that a caller marks on a PlanProof rendering of ResPlan geometry. It returns one of ten classes. The caller supplies the image and the rectangle in the original image coordinates. The output always selects a fitted class, so callers should establish the source style and supported vocabulary before invoking it.

## Training

The RGB model uses 923 labeled crop rows from 80 training groups. Multiple crop margins can show the same object. Training includes two rows labeled `stair` and ten labeled `storage`. The other labels are balcony, bathroom, bedroom, door, front_door, kitchen, living and window. The archive supplies the complete training manifest, crops, features implementation, fit command and original coefficients.

Each region contributes 4,273 visual features from a 48 × 48 resized crop, including a color histogram, spatial gradients, block color means and the original region aspect ratio. Class-balanced multinomial logistic regression fits ten linear class scores. A crop's position is supplied by the caller. Layout discovery, routing, measurement and document question answering require separate components.

## Development evidence

The reference labels come from publisher geometry. Each fresh panel uses one supplied region per source group and excludes the earlier panels and recorded fitting groups. RGB and transformed versions of a panel share the same cases. ResPlan renders contain semantic colors and added room labels. The measurements apply to this renderer and these crops. Performance on independently scanned plans and end-to-end drawing questions remains unmeasured for these weights.

| ResPlan panel | Compared weights | Correct region labels |
|---|---|---|
| First 96 groups, original color | RGB / training-majority class | 96 / 24 of 96 |
| First 96 groups, same images converted to grayscale | RGB | 24 of 96 |
| Next 96 groups, original color | RGB | 96 of 96 |
| Next 96 groups, ordinary grayscale | RGB / grayscale specialist | 30 / 92 of 96 |
| Same second panel, semantic fills replaced with one gray value | RGB / grayscale specialist | 3 / 1 of 96 |
| Final 96 new groups, same uniform-fill transformation | RGB / grayscale / neutral-trained / training-majority | 2 / 1 / **55** / 28 of 96 |
| Same final groups, uniform fill and all added text and legend removed | Frozen neutral-trained / training-majority | **55** / 28 of 96 |

Ordinary grayscale preserves intensity differences between semantic classes. All 62 paired changes in correctness on the second panel favored the grayscale specialist. With a uniform fill, the gray specialist fell below the training-majority guess of 27/96. The first two panels cover eight classes. They provide no accuracy estimate for stair or storage. The separately fitted FloorPlanCAD research model and its drawings are outside this release.

The neutral-trained classifier reached 57.3% on the final panel (95% Wilson interval 47.3–66.7%). Macro recall over the ten observed classes was 48.0%. It recognized 12/12 bedrooms, 8/10 bathrooms, 9/19 doors and 11/28 windows. The panel contains one garden outside the training vocabulary, one storage room and zero stairs. The garden remains in the denominator. Room names and wall geometry remained visible in this condition. Per-class counts and frozen run fingerprints are in [evaluation.json](evaluation.json).

The 80 fitting groups contain five exact IDs from the published ResPlan-FP test split. No recovered augmentation parent or known retained duplicate mate from that test is among the 80. ResPlan-FP is a same-source benchmark with documented overlap for these weights.

For the text ablation, the original renderer reproduced all 96 evaluated PNGs byte for byte from source geometry. A second pass omitted text, its white backgrounds and the legend. All other geometry and coordinates were fixed. Removing these overlays changed pixels inside 37 regions. Their score stayed at 28/37. Five decisions changed, with two gained correct answers, two lost and one change between wrong classes. The remaining 59 regions retained every prediction. This identifies a measurable signal from the remaining drawing and supplied box on this cohort. The experiment does not estimate performance on independent drafting styles.

## Selecting a model

For a known ResPlan rendering converted to grayscale, add `--gray-model ResPlan-gray.npz` to the RGB prediction command. The CLI selects this head only when all RGB channels agree throughout the page. To refit it on the supplied corpus, add `--grayscale` to the fit command. The release was exercised on private remote CPUs.

For the uniform-fill condition, pass the original PlanProof render and its box to the neutral-trained model. The CLI collapses the 13 known semantic fill colors and converts the result to grayscale. A previously converted ordinary grayscale page has already lost the colors needed for this operation.

```sh
python resplan_roi.py predict --style neutral --model ResPlan-neutral.npz --image plan.png --bbox 100 100 450 650
python resplan_roi.py fit --style neutral --manifest training/train.jsonl --out retrained-neutral.npz
```

The coordinates in this example illustrate the normalized 0–1000 box syntax; the package README includes an executable example with a provided crop.

The reference RGB refit reproduced the class decisions on all 923 training rows. The maximum absolute coefficient and intercept differences were below 2.1 × 10⁻¹². The grayscale refit also matched all 923 training decisions, with maximum differences of 0.00318 for coefficients and 0.02532 for intercepts. Use the included weight hashes to reproduce the evaluated releases. The refit checks compare training predictions and do not measure generalization.

On a single BLAS thread, the standalone neutral refit also agreed with the evaluated neutral head on all 923 training decisions. Both got 658 training labels right. Its maximum coefficient difference was 0.0160 and maximum intercept difference was 0.2705. The archive includes the original evaluated coefficients and numerical reproduction receipts.

With the original worker's default BLAS thread settings, a separate free CPU worker refitted the neutral model from the portable training archive in 287 solver iterations and reproduced its entire NPZ file byte for byte. Its SHA-256 is `882ad805d13af696bb70adade19ccc0c76e056667a954523efbc2ecd395f6081`. All coefficients and intercepts were identical. For this reference environment, leave BLAS thread settings at their worker defaults.

Training and inference code is MIT licensed. The model weights and derived training data carry CC BY 4.0 with attribution. [Sources and changes](NOTICE.md)
