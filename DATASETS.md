# Datasets used in Physio AI

This project uses third-party motion datasets for threshold calibration and form-check research. **Do not redistribute** datasets whose licenses forbid it. Cite sources in any publication that uses derived thresholds or figures.

## REHAB24-6

- **DOI:** [10.5281/zenodo.13305826](https://doi.org/10.5281/zenodo.13305826)
- **License:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — noncommercial use only; attribution required. For commercial use contact the authors (see Zenodo record).
- **Required citation:**
  > Černek, A., Sedmidubsky, J., Budikova P.: "REHAB24-6: Physical Therapy Dataset for Analyzing Pose Estimation Methods." 17th International Conference on Similarity Search and Applications (SISAP). Springer, 2024.
- **Local path:** `datasets/rehab24-6/`
- **What we keep locally (selective):** `Segmentation.csv`, `Segmentation.txt`, `joints_names.txt`, `2d_joints.zip` (skeleton). `videos.zip` is **not** downloaded by default — only if visual spot-checking is needed after joint analysis.
- **Exercises of interest:** Ex3 Push-ups (**built-in `push_up`** —
  `EX3_PUSHUPS_ANALYSIS.md`), Ex2 Arm VW (**built-in `arm_vw`** —
  `EX2_ARM_VW_ANALYSIS.md`), then Ex4 Leg abduction.

## UI-PRMD

- **Source notes:** `datasets/ui-prmd/SOURCE.txt`
- **License:** Open Data Commons PDDL v1.0
- **Paper:** Vakanski, Jun, Paul, Baker. *Data* 2018, 3(1), 2. https://doi.org/10.3390/data3010002

## EC3D

- **Local path:** `datasets/ec3d/`
- See that folder / project notes for download provenance and exercise-specific calibration use.
