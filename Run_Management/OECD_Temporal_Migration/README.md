# OECD migration experiment runner

The runner keeps temporary files, logs, status, process records, and caches under the checkout's ignored `.runtime/oecd_temporal_migration/` directory. The default experiment output is `Results/oecd_temporal_migration/gated/`. Set `TMP_ROOT` only to a child of the repository root. The concatenation branch uses its own experiment tag and output directory.

## DGX GPU policy

On the DGX, create the ignored file `Run_Management/OECD_Temporal_Migration/.env.dgx-gpu` with the UUID assigned to this account. The file is matched by `.gitignore` and is not part of the repository history.

```bash
gpu_uuid='GPU-<assigned UUID>'
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export SINGULARITYENV_CUDA_DEVICE_ORDER=PCI_BUS_ID
export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$gpu_uuid"
export APPTAINERENV_CUDA_DEVICE_ORDER=PCI_BUS_ID
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$gpu_uuid"
export NVIDIA_VISIBLE_DEVICES="$gpu_uuid"
```

Replace the placeholder with the host UUID. The runner checks that all device masks and ordering variables agree. Managed GPU jobs use logical `cuda:0`. CPU jobs receive an empty CUDA visibility mask. Set the Singularity image and Python path in the shell before launching jobs.

```bash
export EXECUTION_BACKEND=singularity
export IMAGE=/path/to/project-image.sif
export CONTAINER_PYTHON=/path/inside/container/bin/python
bash Run_Management/OECD_Temporal_Migration/scripts/test_dgx_cuda.sh
```

The smoke command checks that the UUID appears once in host `nvidia-smi` output, then runs the CUDA model check through the managed launcher. It checks CUDA visibility and exercises a forward pass, backward pass, and optimizer update for the full model and both structural tower knockouts.

## HPO and experiment commands

The default HPO run selects Random Forest, logistic surge classification, and the Minakawa comparison models. Neural tower and Fusion HPO remain optional. Use the same option when resuming an interrupted neural search.

```bash
bash Run_Management/OECD_Temporal_Migration/scripts/run_hpo.sh run
bash Run_Management/OECD_Temporal_Migration/scripts/run_hpo.sh resume
bash Run_Management/OECD_Temporal_Migration/scripts/run_hpo.sh run --with-neural-hpo
bash Run_Management/OECD_Temporal_Migration/scripts/resume.sh hpo --with-neural-hpo
```

Run the training and evaluation stages after the required model selections are available.

```bash
bash Run_Management/OECD_Temporal_Migration/scripts/run_training.sh run
bash Run_Management/OECD_Temporal_Migration/scripts/run_evaluation.sh run
bash Run_Management/OECD_Temporal_Migration/scripts/resume.sh training
bash Run_Management/OECD_Temporal_Migration/scripts/resume.sh evaluation
```

## Runner checks

These shell checks use local fixtures and do not require access to the data or a GPU.

```bash
bash Run_Management/OECD_Temporal_Migration/scripts/test_runtime_config_contract.sh
bash Run_Management/OECD_Temporal_Migration/scripts/test_backend_dispatch.sh
bash Run_Management/OECD_Temporal_Migration/scripts/test_dgx_environment.sh
bash Run_Management/OECD_Temporal_Migration/scripts/test_hpo_runner_contract.sh
```
