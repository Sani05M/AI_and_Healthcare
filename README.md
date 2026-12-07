# Secure Federated Teacher–Student Framework for Privacy-Preserving Chest X-ray Report Generation

> **Research Prototype — Not a Clinical Diagnostic System.**  
> All MIMIC-CXR images, reference reports, patient identifiers, and per-case Teacher evaluations remain strictly local inside each federated client. Only compatible Student LoRA adapter parameters and aggregate counts/scalar metrics are communicated.

---

## 1. Overview & Motivation

Automated chest X-ray (CXR) report generation using Vision-Language Models (VLMs) faces two coupled challenges in healthcare:
1. **Report-quality alignment:** Standard supervised fine-tuning (SFT) optimizes token-level cross-entropy against one reference phrasing without explicitly penalizing clinical omissions or unsupported hallucinations across alternative candidate generations.
2. **Data privacy & governance:** Clinical CXR images and radiology reports cannot be pooled centrally across institutions.

This repository implements a **Secure Federated Teacher–Student Framework** combining:
- **Student VLM:** `Qwen/Qwen2.5-VL-3B-Instruct` with 4-bit NF4 quantization and LoRA adapters (`r=16`, `lora_alpha=32`, 7 target modules).
- **Local Frozen Teacher LLM:** `Qwen/Qwen2.5-7B-Instruct` (text-only, `requires_grad=False`, `.eval()`), comparing $K=5$ stochastic Student candidate reports against the local authorized reference report using a versioned (`v1.0`) structured JSON rubric.
- **Differentiable Teacher-Feedback Optimization:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{SFT}} + \lambda \cdot \mathrm{KL}\big(P_{\text{teacher}} \,\|\, P_{\text{student}}\big)$$
  where $P_{\text{teacher}} = \mathrm{Softmax}(s_{\text{teacher}} / T_t)$ is detached and $P_{\text{student}} = \mathrm{Softmax}(\ell_{\text{student}} / T_s)$ is computed via differentiable, length-normalized teacher-forced sequence log-likelihoods over candidate report tokens.
- **Federated Aggregation & Security:** Modern Flower (`ServerApp` / `ClientApp` / `ArrayRecord` / `ConfigRecord`) with sample-weighted **FedAvg** over **LoRA-only** parameters and **SecAgg+** (`SecAggPlusWorkflow` + `secaggplus_mod`).

---

## 2. System Architecture

```mermaid
flowchart LR
    Coord["Flower ServerApp\n(FedAvg + SecAggPlusWorkflow)"] -->|"Broadcast Global LoRA"| C1
    Coord -->|"Broadcast Global LoRA"| C2
    Coord -->|"Broadcast Global LoRA"| C3

    subgraph C1["Federated Client k (1..3, Local Data Sealed)"]
        Img["Local CXR + Reference Report"] --> Stu["Student: Qwen2.5-VL-3B + LoRA\n(5 Candidate Reports)"]
        Stu --> Tea["Frozen Teacher: Qwen2.5-7B\n(Structured JSON Rubric v1.0)"]
        Tea -->|"P_teacher (detached)"| Loss["L_SFT + lambda * KL(P_teacher || P_student)"]
        Stu -->|"P_student (differentiable)"| Loss
        Loss -->|"Backprop into LoRA only"| Upd["Updated Student LoRA"]
    end

    Upd -->|"secaggplus_mod\n(Masked LoRA Update)"| Coord
```

---

## 3. Repository Structure

```text
Healthcare Project/
├── configs/
│   ├── base.yaml                 # Dataset & project settings
│   ├── model.yaml                # Student (3B+LoRA) & Teacher (7B frozen) configs
│   ├── training.yaml             # SFT + KL feedback + generation hyperparameters
│   ├── secaggplus.yaml           # 3-client SecAgg+ cryptographic/quantization params
│   ├── simulation_iid.yaml       # 3-client IID simulation config
│   └── simulation_noniid.yaml    # 3-client Non-IID simulation config
├── src/
│   ├── data/                     # Metadata validation, manifests, PIL Dataset, partitioning
│   ├── models/                   # Standardized Student & frozen Teacher loaders
│   ├── generation/               # K=5 trajectory generation & refusal filtering
│   ├── evaluation/               # Teacher rubric v1.0, NLG, clinical wrappers, bootstrap CIs
│   ├── training/                 # SFT, KL alignment losses, SingleClientTeacherStudentTrainer
│   └── federated/                # Adapter serialization, FedAvg, SecAgg+, Flower apps, simulator
├── tests/                        # Unit & integration tests (unittest)
├── data/manifests/               # Non-destructive audit of processed_dataset/ (30,633 pairs)
├── Patient_Disjoint_Partitioning.ipynb
├── Teacher_Feedback_Optimization.ipynb
├── Federated_Learning_Implementation.ipynb
├── Federated_Evaluation_Analysis.ipynb
├── IMPLEMENTATION_STATUS.md
└── pyproject.toml
```

Original notebooks (`Data_Loading.ipynb`, `Dataset_Preprocessing.ipynb`, `Student_Model.ipynb`, `Multi_Trajectory_Generation.ipynb`, `Teacher_Model.ipynb`, `Teacher_Scoring.ipynb`, `Final_Result.ipynb`) and existing checkpoints (`Finetuned Model/`, `Qwen2.5VL_Finetuned/`) are preserved untouched.

---

## 4. Installation & HPC Setup

```bash
# 1. Create clean environment (Python >= 3.10, CUDA 12.x)
pip install -e .

# 2. Install Flower + evaluation + test dependencies on HPC
pip install -e ".[federated,eval,dev]"
```

**Recommended HPC Hardware:** NVIDIA L40S (~44 GB VRAM). For single-GPU simulation, `src/federated/simulation.py` executes clients sequentially (`sequential_client_execution: true`) so only one Student+Teacher pair is resident at a time.

---

## 5. Reproducing the Workflow

1. **Dataset Audit & Patient-Disjoint Partitioning (`Phase 1`):**
   - Run `Patient_Disjoint_Partitioning.ipynb` after supplying a verified MIMIC-CXR metadata CSV (`subject_id`, `study_id`, `dicom_id`) matching `data/dataset_row_metadata_mapping_TEMPLATE.csv`.
   - Sequential sample indices are **never** used as patient IDs; `partition_by_patient` fails safely if `subject_id` is missing or unverified.
2. **Single-Client Teacher-Feedback Optimization (`Phases 2–5`):**
   - Run `Teacher_Feedback_Optimization.ipynb` (configured by `configs/model.yaml` and `configs/training.yaml`).
3. **Three-Client Federated Learning with FedAvg + SecAgg+ (`Phases 6–8`):**
   - Run `Federated_Learning_Implementation.ipynb` (configured by `configs/simulation_iid.yaml` / `configs/simulation_noniid.yaml` and `configs/secaggplus.yaml`).
4. **Evaluation & Figures (`Phase 9`):**
   - Run `Federated_Evaluation_Analysis.ipynb` to compute BLEU-1, BLEU-4, ROUGE-L, METEOR, BERTScore, optional CheXbert/RadGraph F1, bootstrap CIs, and plots in `outputs/figures/` and `outputs/metrics/`.

---

## 6. Running the Test Suite

```bash
python -m unittest discover -s tests -v
```

---

## 7. Privacy, Security & Research Limitations

- **Simulated Clients:** Three logical clients running on one HPC environment represent simulated federated learning, not three independent hospitals.
- **SecAgg+ Scope:** Flower's `SecAggPlusWorkflow` protects individual plaintext client LoRA updates from the coordinator under semi-honest / threshold assumptions (`num_clients=3`, `num_shares=3`, `reconstruction_threshold=2`). It does **not** provide Differential Privacy, prevent global model memorization, or defend against malicious poisoning.
- **Text-Only Teacher:** `Qwen/Qwen2.5-7B-Instruct` does not inspect chest X-ray pixels; its evaluation measures alignment against the local authorized reference report.
- **Data Governance:** Follow the PhysioNet MIMIC-CXR Data Use Agreement (DUA). Do not upload raw MIMIC-CXR data or derived weights to unauthorized external services.
