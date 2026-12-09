# AI Healthcare - Teacher-Student Federated Learning Report Package

## Main report
- `AI_Healthcare_Teacher_Student_FL_Project_Report.docx` - editable report.
- `AI_Healthcare_Teacher_Student_FL_Project_Report.pdf` - print-ready PDF (rendered from the DOCX).

## Evidence-derived figures
- `figures/01_system_architecture.png`
- `figures/02_client_training_loss.png`
- `figures/03_teacher_feedback_activity.png`
- `figures/04_validation_metrics.png`

## CSV source data
- `data/training_step_metrics.csv` - 2000 sample-level training records.
- `data/client_training_summary.csv` - client metrics and loss summaries.
- `data/teacher_feedback_events.csv` - 198 scheduled Teacher evaluation records.
- `data/validation_metrics.csv` - selected 50-sample validation metrics.
- `data/federated_round_summary.csv` - round and adapter metadata.

## Primary experiment
- Training run: `image_level_federated_2000_20261209_131955`
- Evaluation run: `evaluation_global_50_20261209_154352`
- Client sizes: 667 / 667 / 666
- Federated rounds: 1
- Mean total training loss: 1.898738
- Teacher evaluation events: 198; feedback applied: 141; gated skips: 57
- Validation: 50/50 successful generations
- BLEU-1: 0.188227; BLEU-4: 0.027482; ROUGE-L: 0.197875

## Interpretation / limitations
- The Student is multimodal; the frozen Teacher is text-only.
- Teacher feedback is an auxiliary, reliability-gated term; SFT is computed on every record.
- The run used image-level IID partitioning, not patient-disjoint partitioning.
- Three logical clients ran sequentially on one NVIDIA L40S; this is a simulation, not multi-site deployment.
- Only one federated round is present; multi-round convergence is not established.
- Clinical metrics (CheXbert, RadGraph, RadCliQ) are unavailable in the archived evaluation.
- Qualitative examples show important omissions and inaccurate device descriptions; no clinical-use claim is supported.
- The global adapter weight file was not copied into the evidence bundle. The hash is recorded in the report for verification against the HPC checkpoint.

The report cover includes blank identity/institution/supervisor fields for the project team to complete.
