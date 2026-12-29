# Real-Time Financial Fraud Detection Platform (GraphSAGE + Redis Streams + Azure AKS)

[![CI/CD](https://github.com/RuikeYuan/fraud-detection-data-api/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/RuikeYuan/fraud-detection-data-api/actions/workflows/ci-cd.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end real-time financial fraud detection system combining **PyTorch Geometric Heterogeneous GraphSAGE**, **Redis Streams** for incremental graph construction, **FastAPI** microservices for graph preprocessing and live risk scoring, and **Azure Kubernetes Service (AKS)** infrastructure provisioned via **Azure Bicep**.

> Built on the PaySim financial transaction dataset to detect multi-hop fraud rings (`TRANSFER` / `CASH_OUT` chains) with low-latency stream scoring and cloud-native deployment.
>
> **Branches:** `main` contains the core GraphSAGE GNN, Redis Streams pipeline, FastAPI services, and Azure AKS/Bicep deployment. Extended agentic investigation and parallel Kafka/Airflow pipelines are developed on [`model`](../../tree/model) and [`parallel-processing`](../../tree/parallel-processing).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Ingestion & Streaming"]
        TX["PaySim Transactions / CSV"] --> PRODUCER["Stream Producer"]
        PRODUCER --> RSTREAM["Redis Streams"]
    end

    subgraph DataService["2. Graph Preprocessing API (:8000)"]
        RSTREAM --> CONSUMER["Async Stream Consumer\n(rebuild every 500 tx)"]
        CONSUMER --> HETERO["PyG HeteroData\n(customer 8d / merchant 4d + reverse edges)"]
        HETERO --> DATAAPI["FastAPI Data Service\n(/heterodata, /refresh, /stream/status)"]
    end

    subgraph ModelService["3. GraphSAGE Inference API (:8001)"]
        HETERO --> GNN["2-Layer Hetero GraphSAGE\n(17,473 params)"]
        GNN --> MODELAPI["FastAPI Scoring Service\n(/predict/transaction, /predict/batch,\n/graph/stats, /health)"]
    end
```

---

## Key Features

- **Heterogeneous Graph Neural Network (`fraud-gnn-model/model/graphsage.py`)**
  - 2-layer `HeteroConv` with edge-type-specific `SAGEConv` over `customer` (8-dim) and `merchant` (4-dim) nodes, capturing two-hop fraud chains (`A -> B -> C`) with reverse message-passing edges.
  - Handles severe class imbalance (`0.112%` raw transaction fraud rate; `1.48%` account-level fraud rate) with class-weighted `BCEWithLogitsLoss` (`pos_weight = 66.6`) and early stopping.
- **Real-Time Stream Pipeline (`pipeline/`)**
  - Asynchronous Redis Streams producer/consumer incrementally updates the live transaction graph and periodically rebuilds PyTorch Geometric `HeteroData` without blocking HTTP requests.
- **Two Decoupled FastAPI Microservices**
  - **Graph Preprocessing API** (`api/main.py` — `GET /heterodata`, `POST /refresh`, `GET /stream/status`)
  - **GNN Inference API** (`fraud-gnn-model/api/main.py` — `POST /predict/transaction`, `POST /predict/batch`, `GET /graph/stats`, `GET /health`) with O(1) cached node fraud probability lookups and periodic graph re-inference.
- **Azure IaC & Kubernetes Deployment (`azure/`)**
  - **Azure Bicep** (`azure/main.bicep`) provisions **Azure Container Registry (ACR)** + **AKS** (`SystemAssigned` Managed Identity, Azure CNI, Standard Load Balancer) and automatically binds the **`AcrPull`** RBAC role to the AKS kubelet identity for passwordless private image pulls.
  - **Kubernetes Manifests** (`azure/k8s-deployment.yaml`) deploy a 2-replica API Deployment + Redis inside a dedicated `fraud-detection` namespace with CPU/Memory requests & limits and readiness/liveness probes.

---

## Verified Model Performance

Evaluated on a PaySim sample of **1,059,516 transactions** (`80,486` customer nodes with degree >= 2; `56,340` train / `12,072` val / `12,074` test — see [`fraud-gnn-model/checkpoints/train.log`](fraud-gnn-model/checkpoints/train.log)):

| Metric | Test Set Score |
| :--- | :---: |
| **AUC-ROC** | **0.9990** |
| **AUC-PR** | **0.9349** |
| **Fraud F1-Score** | **0.9086** |
| **Fraud Recall** | **1.00** (179 / 179 fraud accounts) |
| **Fraud Precision** | **0.83** |
| **Model Size** | `17,473` parameters (CPU-friendly) |

---

## API Endpoints

### Graph Preprocessing API (`api/main.py`)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/heterodata` | Summary of the current PyG `HeteroData` graph |
| `POST` | `/refresh` | Reload transaction CSV and rebuild the heterogeneous graph |
| `GET` | `/stream/status` | Redis Stream consumer progress and live graph statistics |

### GraphSAGE Inference API (`fraud-gnn-model/api/main.py`)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/predict/transaction` | Real-time fraud probability & risk assessment for a single transaction |
| `POST` | `/predict/batch` | Batch fraud scoring for multiple transactions |
| `GET` | `/graph/stats` | Current online graph node/edge counts and rebuild counters |
| `GET` | `/health` | Service & model readiness health check |

---

## Repository Structure

```text
fraud-detection-data-api/
├── api/
│   └── main.py                 # Graph preprocessing FastAPI service (:8000)
├── pipeline/
│   ├── data_pipeline.py        # CSV ingestion & PyG HeteroData builder
│   ├── stream_producer.py      # Redis Streams transaction producer
│   ├── stream_consumer.py      # Async Redis Streams consumer
│   └── run_etl.py              # Offline ETL helper
├── fraud-gnn-model/
│   ├── api/
│   │   └── main.py             # GraphSAGE inference FastAPI service (:8001)
│   ├── model/
│   │   ├── graph_builder.py    # PaySim node/edge feature engineering
│   │   ├── graphsage.py        # 2-layer HeteroConv GraphSAGE model
│   │   └── trainer.py          # Class-weighted training loop & early stopping
│   ├── checkpoints/            # Trained weights, config, builder, and train.log
│   ├── train.py                # Offline training entrypoint
│   ├── demo.py                 # Local inference demo
│   └── requirements.txt        # GNN model & inference dependencies
├── azure/
│   ├── main.bicep              # Azure Bicep IaC (ACR + AKS + AcrPull RBAC)
│   └── k8s-deployment.yaml     # Kubernetes Namespace, Deployments, Services, Probes
├── data/
│   └── transactions.csv        # Sample bootstrap CSV
├── docs/
│   ├── architecture.md         # Mermaid architecture diagram
│   └── AZURE_DEPLOY.md         # Step-by-step Azure AKS deployment guide
├── Dockerfile                  # Container build definition
├── deploy.ps1                  # One-click Azure Bicep + ACR + AKS deployment script
├── run_stream.py               # End-to-end Redis stream runner
├── requirements.txt            # Data API & Redis dependencies
└── LICENSE                     # MIT License
```

---

## Quick Start (Local)

### 1. Prerequisites
- Python 3.10+
- Redis (`redis://localhost:6379`)

### 2. Run the Graph Preprocessing API (`:8000`)
```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Train or Run the GraphSAGE Inference API (`:8001`)
```bash
cd fraud-gnn-model
pip install -r requirements.txt

# Optional: retrain on PaySim CSV
python train.py

# Serve real-time fraud scoring API
uvicorn api.main:app --host 0.0.0.0 --port 8001
```

---

## Azure AKS Deployment & CI/CD (GitHub Actions + Bicep + Kubernetes)

Every push and pull request runs [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml):
1. **Shift-Left Validation (Zero-key CI)**: Python syntax check, `az bicep build` IaC compilation, strict `kubeconform` Kubernetes manifest validation, and Trivy config scan.
2. **Container Build & Scan**: Reproducible Docker Buildx build tagged by immutable commit SHA (`${{ github.sha }}`) + Trivy vulnerability scan.
3. **Conditional CD to AKS**: Automatically deploys Bicep, pushes the immutable image to ACR, applies Kubernetes manifests, and verifies `kubectl rollout status` when repository variable `AZURE_DEPLOY_ENABLED=true` and secret `AZURE_CREDENTIALS` are set.

Manual deployment instructions are also documented in [`docs/AZURE_DEPLOY.md`](docs/AZURE_DEPLOY.md) (or run [`deploy.ps1`](deploy.ps1)):

```bash
# 1. Create resource group & provision ACR + AKS (with Managed Identity AcrPull RBAC)
az group create --name fraud-detection-rg --location westeurope
az deployment group create \
  --resource-group fraud-detection-rg \
  --template-file azure/main.bicep

# 2. Build & push container image to ACR
az acr login --name <acrName>
docker build -t <acrLoginServer>/fraud-detection:<commit-sha> .
docker push <acrLoginServer>/fraud-detection:<commit-sha>

# 3. Deploy to AKS
az aks get-credentials --resource-group fraud-detection-rg --name frauddet-aks
sed "s|__ACR_LOGIN_SERVER__|<acrLoginServer>|g; s|__IMAGE_TAG__|<commit-sha>|g" \
  azure/k8s-deployment.yaml | kubectl apply -f -
```

---

## Production Hardening Roadmap (Enterprise / Banking Readiness)

This repository started as a hackathon prototype. Hardening it for a regulated enterprise banking environment would prioritize:

- **Infrastructure & Network Isolation**: Disable ACR `adminUserEnabled` (Managed Identity only), deploy AKS as a **Private Cluster** with **Private Endpoints**, and front services with an HTTPS Ingress/WAF rather than a public HTTP `LoadBalancer`.
- **Kubernetes Security & Resilience**: Separate lightweight `/healthz` & `/readyz` probes (decoupled from heavy graph endpoints), enforce `runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `drop: ["ALL"]`, `NetworkPolicy`, `HorizontalPodAutoscaler`, and `PodDisruptionBudget`.
- **Managed State & Secrets**: Replace the single-replica in-cluster Redis Deployment with HA **Azure Cache for Redis** (TLS) and mount runtime secrets via **Azure Key Vault CSI Driver**.
- **Container Build Hygiene**: Copy `requirements.txt` and install dependencies before copying source code to preserve Docker layer caching, pin base image versions/digests, and run CI vulnerability scanning (Trivy / Microsoft Defender).

---

## License

This project is licensed under the [MIT License](LICENSE).
