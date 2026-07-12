# Evaluation Agent Harness

```bash
docker pull ghcr.io/mahadsultanchaudhary/evaluation-agent:latest
```

## The Fundamentals

### Project Title

**Evaluation Agent Harness**

### Description

An automated, multi-model evaluation harness built to ingest, classify, and concurrently process structured functional tasks. By leveraging specialized open-source language models through dynamic routing mechanics and local heuristics, it provides a resilient execution core designed to minimize inference latency and maximize zero-token processing efficiency.

---

## ⚙️ Setup & Deployment

### Prerequisites

- **Docker:** v20.10.0 or higher
- **Python:** v3.11 (if running or developing locally without Docker)
- **Operating System Platform:** `linux/amd64` compatibility (native or cross-compiled)

### Environment Variables

The application relies on the following environment variables injected at runtime:

| Variable Name | Description | Example / Required Format |
|---------------|-------------|---------------------------|
| `FIREWORKS_API_KEY` | Dedicated API access token for remote inference models. | `your_api_key_here` |
| `FIREWORKS_BASE_URL` | Base endpoint URL for the OpenAI-compatible client API. | `https://api.fireworks.ai/inference/v1` |
| `ALLOWED_MODELS` | Comma-separated strings designating the active model routing list. | `kimi-k2p7-code,minimax-text` |

### Installation

Clone this repository and prepare your local directory:

```bash
git clone https://github.com/mahadsultanchaudhary/evaluation-agent.git
cd evaluation-agent
```

### Running the App

#### Method 1: Running via Local Python Environment

Install dependencies locally and execute the evaluation core manually:

```bash
pip install -r requirements.txt

export FIREWORKS_API_KEY="your_api_key"
export FIREWORKS_BASE_URL="https://api.fireworks.ai/inference/v1"
export ALLOWED_MODELS="accounts/fireworks/models/kimi-k2p7-code,accounts/fireworks/models/minimax-m3"

python agent.py
```

#### Method 2: Local Docker Container Testing

Build the standalone image locally and execute it with runtime context:

```bash
# Build the local container
docker build -t evaluation-agent:latest .

# Run the container with your secrets and testing environment parameters
docker run --rm \
  -e FIREWORKS_API_KEY="your_actual_api_key" \
  -e FIREWORKS_BASE_URL="https://api.fireworks.ai/inference/v1" \
  -e ALLOWED_MODELS="kimi,minimax" \
  evaluation-agent:latest
```

---

## 🚀 Usage & Features

### Key Features

- **Local Heuristics Engine:** Intercepts basic arithmetic operations locally via safe regex evaluation to achieve absolute zero-token inference overhead.
- **Dynamic Functional Routing:** Classifies incoming raw text strings into distinct intent buckets (e.g., Coding, Logic, Math, Sentiment, Extraction) and maps them to specialized model endpoints.
- **Defensive Post-Processing Extraction:** Uses deterministic programmatic regular expressions to parse out code blocks directly from reasoning model outputs, entirely neutralizing verbose inner monologues and erratic markdown tag formatting.
- **Concurrent Threaded Architecture:** Executes independent payloads concurrently using a pooled worker thread structure, keeping execution windows compact and highly performant.

### Data Flow

```text
     [ Input Payload: tasks.json ]
                   │
                   ▼
     ┌───────────────────────────┐
     │ evaluate_local_heuristics │ ──(Matches Math)──► [ Save Local Result ]
     └───────────────────────────┘                                │
                   │                                              │
             (No Local Match)                                     │
                   │                                              │
                   ▼                                              ▼
     ┌───────────────────────────┐                      ┌──────────────────┐
     │  classify_task_category   │                      │  Write Back to   │
     └───────────────────────────┘                      │   results.json   │
                   │                                    └──────────────────┘
         [ Category Determined ]                                  ▲
                   │                                              │
                   ▼                                              │
     ┌───────────────────────────┐                                │
     │  get_routing_blueprint    │                                │
     └───────────────────────────┘                                │
                   │                                              │
      [ Selected Model / Prompts ]                                │
                   │                                              │
                   ▼                                              │
     ┌───────────────────────────┐                                │
     │  OpenAI Chat Completion   │                                │
     └───────────────────────────┘                                │
                   │                                              │
            [ Raw Answer ]                                        │
                   │                                              │
                   ▼                                              │
     ┌───────────────────────────┐                                │
     │    extract_clean_code     │                                │
     │  (Strips Inner Monologue) │                                │
     └───────────────────────────┘                                │
                   │                                              │
            [ Clean Answer ] ─────────────────────────────────────┘
```

---

## 🛠️ Prototyping & Architecture Notes

During the early exploration and testing phases of this engine, prototyping and experimentation were conducted using local **AMD processing resources**.

This specialized compute setup was utilized to run small-scale, open-source language models locally. By testing structural interactions, prompting behaviors, and processing pipeline assumptions against these local models, it became clear how highly interactive reasoning architectures handle structural text constraints.

Observing how these models natively handle task multi-threading and code blocks directly influenced the design of the post-processing engine. This process shaped the structural heuristics and clean extraction functions inside `agent.py`, long before deploying the final system pipeline to cloud-based routing models.

---

## 📁 Project Architecture

```text
.
├── Dockerfile          # Linux/amd64 compatible containerization manifest
├── README.md           # Application documentation and setup manual
├── agent.py            # Primary concurrent harness execution source code
└── requirements.txt    # Frozen Python library packaging dependencies
```
