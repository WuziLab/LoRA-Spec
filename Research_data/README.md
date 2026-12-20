# Recovering and reusing LoRA updates without the original base model

Qingyuan Huang, Zhenlin Cheng and Kunchang Li

This archive contains the derived numerical results for the paper. To verify the archive, extract it and run
    python3 check_results.py
with Python 3.10 or later. This uses only the standard library. It checks all file hashes and table lengths, then recomputes selected comparisons from the included rows. It does not train or run models.

## Reading the data

The UTF-8 CSV files use fractions for errors, accuracy, agreement and disagreement unless a file or column has the suffix _pct. Angles are in degrees and times in seconds. A blank field means the quantity is unavailable or inapplicable. The tables.csv file lists the result tables and row counts. The sources.csv file identifies upstream resources. No model weights, prompts, original answers, dataset labels or generated texts are distributed here.

A layer identifies a matrix in the pretrained model. The task is the adapter or evaluation dataset as indicated below. Seed and group identify paired runs within an experiment. They do not match across experiments. A correction is an item missed by the base and answered correctly by the original adapter. Transfer uses an estimated update on the original base. Reconstruction uses the fitted base.

Mean and LR-Mean are naive_mean and lowrank_mean. The sdt_fixed, sdt_at_spec, sdt and sdt_native32 rows correspond to fixed rank, scheduled rank within Spec's time, scheduled rank at 300 steps and its FP32 variant. Spec is spec and Spec+ALS is spec_als (eight steps). An explicit numerical suffix on an ALS method gives the number of refinement steps. The quant field identifies checkpoint precision, with int8_row denoting row-wise INT8.

## Results by experiment

* geometry (Figure 3 and Supplementary Section B.2). The principal angles are JSON arrays for each pair of tasks, matrix and side (U for column, V for row). In controlled.csv, take the median over four tasks for each angle and replicate and then the median over five replicates. Replicate-level quantities appear once per group. In row_spaces.csv each original matrix has 20 independent resamplings. The figure pairs the original error with the median of its resamplings. The text also pools the 1,440 draws.
* public (Table 5 and Figure 4). For each of the 72 matrices, average relative errors over eight adapters. Take medians within each of the 24 blocks, then the median over blocks. The seven classification tasks provide 58,308 items per precision. Each item is indexed within task from zero. Correctness and agreement with the original adapter are separate indicators. In paired_changes, a gain for the second estimator means only it agrees with the original. In matched_sdt, cap is the time of Spec on that matrix.
* qwen (Table 6). Sum squared differences and squared norms over 112 matrices before taking the square root of their ratio. The HellaSwag rows identify the same 1,000 items in each variant by sample identifier. The masked_oracle_release variant is the original attention-only Commonsense170K model. The interval endpoints use paired question resampling as described in Supplementary Section B.6.
* sharing (Figure 5 and Table 7). For BF16 FLAN-T5 compare five pairs of frozen projections. Within seed take the median over 216 matrix and task pairs, then the median over seeds. Prediction metrics weight each task and seed equally. Projected errors use the separate FP64 four-task study with eight known shared directions. CLIP uses four tasks and three paired seeds with the same learning rate of 0.0015 for both frozen conditions. All CLIP metrics except counts are percentages.
* merging (Table 8 and Section 5.3). The recovered estimates use INT8 checkpoints and seven classification tasks. Weight each task by its item count. For exact_shifts, compare equivalent decompositions of three exact checkpoints by group. The affine_mean coefficients are 1/3, and task_arithmetic uses 0.3. Agreement is measured against the corresponding unshifted merge.
* bounds (Section 5.4.1). A blank setting denotes the eight public adapters. The remaining rows refer to three trained adapters at FP16. A blank update_bound_rms indicates no finite bound. In public_pairs, noise is the sum of the rounding budgets and t is the smallest retained singular value.
* screening (Figure 6 and Supplementary Table B.2). Both precisions use the same 21 four-task collections trained at learning rate 0.001. The columns relative_tail and separation measure the retained singular value relative to the largest and the separation from the next direction, respectively. Negate every score except relative_residual and mu before ranking. For the residual cutoff, exclude all seven collections from the current seed, take the median over the other 14 and retain values strictly below it. Disagreement averages four tasks after Spec+ALS transfer.
* sensitivity (Table 9 and Supplementary Tables B.1 and B.3). The rank comparison uses the same block aggregation as Table 5 with four adapters. The three- and eight-task timings use INT8. For initialization and drift, take the median over 36 matrix and task pairs across two triples. The structured independent and shared spans correspond to orthogonal and shared row spaces. Eta is drift norm relative to update norm.

## Reproducing the figures

From the extracted archive root, run

    python3 figures/reproduce.py

The plotting scripts use Matplotlib (tested with 3.11.0) and write six vector PDFs under figures. The files overview.pdf and method.pdf are the two explanatory diagrams. The four plots in angles.pdf, public.pdf, sharing.pdf and screening.pdf correspond to Figures 3 through 6, respectively. The script reads the tables in this archive and works without a network connection or GPU.
