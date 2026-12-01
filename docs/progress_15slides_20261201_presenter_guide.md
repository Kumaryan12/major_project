# Fifteen-slide implementation presentation

Prepared 1 December 2026. Scientific evidence through the completed 19 November studies. About 12-15 minutes before discussion.

This is the shortened version of the 65-slide formal deck. It retains its Times New Roman typography, white background, native exhibits and existing signal illustrations. All 65 source slides map into the supporting speaker notes. The original deck is unchanged.

## 1. Implementation progress

- Introduce this as the implementation update after the 7 October presentation. The current evidence ends with the completed 19 November studies.
- The talk summarizes what we built, which hypotheses survived their controls and what still requires independent validation.

Source-deck slides: 1.

## 2. What we had completed in October

- The random-beat and grouped-patient reproduction rows report beat accuracy on the twelve-class task. The later rows concern six-class patient macro F1.
- The weaker external result was an early warning that reproducing a high beat score did not solve generalization.

Source-deck slides: 2.

## 3. Current results in context

- Read the Summary column before comparing numbers. The three-seed mean and a three-seed probability ensemble are different predictors.
- Relative to October, the selected convolution point is roughly 0.116 higher. This historical difference does not isolate a single architectural improvement.
- Most remaining mistakes exchange one MI subtype for another. Healthy-control classification is stronger.

Source-deck slides: 3, 48.

## 4. Measured XYZ and patient-level evaluation

- The public signal example shows measured XYZ, denoising, detector R peaks and the original crop. It is not a validated clinical delineation.
- All visits from one person stay together. Inner patients determine normalization, stopping, feature selection and any learned combination.
- AMI denotes anterior infarction here. Micro F1 equals accuracy and remains secondary.

Source-deck slides: 4, 5, 6.

## 5. Learning morphology directly from XYZ

- This was actual training of the neural models proposed in October. We retained the weak seed rather than reporting only 0.586.
- We also tested patient bags, attention, learned Tucker factors, contrastive losses, raw input, longer crops, regularization and descriptor supervision.
- The learning curve rose as the training-patient budget increased. It does not predict the sample size needed for 0.80.

Source-deck slides: 7, 35, 36, 63.

## 6. Tensor construction and feature studies

- Raw R, denoised D, median M and both residuals form five physical views. The equations verify numerical reconstruction, not clinical meaning.
- Compression refinement, covariance/correlation features, geometry and TabPFN were completed controlled feature studies.
- Graph and signed-lag gains remained uncertain. Local timing failed its predefined coverage gate, so we deferred the full timing classifier.
- The older multiview neural sweep remains paused. Its completed bank audit must not be described as a completed neural sweep.

Source-deck slides: 8, 9, 10, 20, 37, 38, 40, 46, 58.

## 7. Random convolutions improved the DCT control

- The features are fixed random transforms, followed by a fitted ridge head with inner-selected regularization.
- The bank sees each recording median, which compresses beat variation. This motivated all-beat distribution tensors.
- Full ridge scored 0.584266, selected ridge 0.544036 and selected PFN 0.530966. The matched representation contrast is descriptive development evidence.

Source-deck slides: 14, 15.

## 8. Consecutive beats and residual context

- RR timing stays attached to each beat in the shuffled control. Both arms share the symmetrically selected length.
- The direct-morphology residual study had mean beat-only 0.551 versus ordered+auxiliary 0.539. The later ensemble analysis is separate.
- The post-hoc ensemble gain was +0.039458 with interval [-0.034767,+0.112701]. Neural-tensor fusion and staged context learning also failed to establish a gain.

Source-deck slides: 11, 12, 13, 41, 42.

## 9. Preserving variation across all heartbeats

- Each table row is a different study. All entries are complete three-seed ensembles on the original 164 patients.
- The physical tensor uses matched 720-column controls. The stronger-base studies append 144 columns to 3,584 original columns.
- Quantile-minus-spread intervals remain uncertain or unfavorable. In the intact-base spread study, the ensemble point rose but all matched member scores fell.
- Frozen score corrections retained every original predicted label.

Source-deck slides: 17, 18, 43, 60.

## 10. Linear and nonlinear readouts

- The 0.603374 result is a linear representation-selection procedure. It is not a nonlinear breakthrough.
- Selected nonlinear minus selected linear was -0.019441 with interval [-0.048244,+0.005086].
- The fixed convolution-waveform average scored 0.582209 despite complementary errors. We did not fit outer-label weights or class routing.
- Hierarchical classification, partial regional supervision and R-relative pooling retained their own matched controls.

Source-deck slides: 19, 22, 44, 47, 61.

## 11. Source learning and supervised transfer

- The source cohort had 4,096 training and 1,942 validation patients. Both source objectives trained 15 epochs and selected epoch 13.
- Source AP near 0.317 is not six-class target macro F1. The target study replayed all 630 fits and 90 outer models.
- A recording-copy screen found no retrieved candidate among 7,246 source and 391 target recordings. Patient identity across datasets remains unresolved.
- Correct ECG pairing, native unlabeled XYZ, source artery labels, controlled ischemia and partial native mentions all had matched controls. Their source labels differ from PTB infarct regions.

Source-deck slides: 16, 21, 39, 45, 54, 55, 56, 57, 59, 64.

## 12. Recording choice changes the endpoint

- This comparison reuses frozen predictions and fits no new model. All 164 all-record patients still score 0.601801.
- Among 93 repeated-record patients, 57 received different record-level model predictions. This is not evidence of inconsistent clinical diagnoses.
- On 79 patients, matched beat budgets favored later recordings in point estimate, with broad intervals. Re-decoding 158 records and quality proxies did not explain the gap.
- Earliest archived date does not necessarily mean first acute presentation.

Source-deck slides: 23, 24, 25, 62.

## 13. Latest tests on the earliest-record task

- The latest distance study completed on 19 November. It restored 420 new heads, 210 source ridge heads and 120 feature contexts.
- Mahalanobis-minus-ridge was -0.028510 with interval [-0.088700,+0.031304]. More elaborate distance estimation did not help.
- Later-record distillation gave 0.523769, inner-selected duration 0.509127, earliest-record convolutions 0.478122 and ridge256 0.501020.
- The 164-patient one-selected-record sensitivity is also separate from all-record inference.

Source-deck slides: 26, 27, 28, 49, 50, 51.

## 14. Additional data and external validation

- Shandong metadata covers 25,770 records and 24,666 patients, with MI statements for 242 patients. Most refer to old MI and lack full target-region coverage.
- Only about 1 MB of metadata/dictionary was downloaded. A bounded pilot protects laptop storage and avoids an unaudited bulk download.
- Estimated vectors from ECG do not create measured Frank recordings or missing regional ground truth.
- The 20-30-patient partner intake is a feasibility pilot. No independent cohort or external localization score has been obtained.

Source-deck slides: 30, 31, 52.

## 15. Completed work and the next research step

- The contribution includes completed implementations, matched negative results and a clearer examination-policy question.
- The scientific next step combines blinded clinical review with a bounded data-feasibility audit. Register the next comparison before fitting.
- The older multiview sweep remains paused. This presentation revision starts no experiment.
- Full references and supporting experiment details are retained in the native speaker notes.

Source-deck slides: 29, 32, 33, 34, 53, 65.
