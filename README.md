<div align="center">

# Goal Alignment in LLM-Based User Simulators for Conversational AI

[![Paper](https://img.shields.io/badge/arXiv-Paper-red.svg)](https://arxiv.org/abs/2507.20152)

</div>

---
This repository contains the conversation generation and user goal state tracking code for [Goal Alignment in LLM-Based User Simulators for Conversational AI](https://arxiv.org/abs/2507.20152).

## 🚀 Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/Shuhaibm/user_simulator_goal_alignment.git
cd user_simulator_goal_alignment
```

### 2. Set Up Environment
```bash
# Create virtual environment
python3 -m venv env
source env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install todgeneric package
cd conversation_generation/todgeneric
pip install -e .
cd ../..
```

---

## 💬 Conversation Generation

Generate conversations between user simulators and conversational agents for the **MultiWOZ** and **Tau-Bench** datasets.

### Step 1: Set Up API Keys

Configure API for the conversational agent (GPT-4o-mini):

```bash
export OPENAI_API_KEY="your-openai-api-key"
export OPENAI_API_BASE="https://api.openai.com/v1"
```

### Step 2: Start vLLM Server

Start a vLLM server for the user simulator (e.g., Llama-3.3-70B-Instruct):

```bash
vllm serve meta-llama/Llama-3.3-70B-Instruct --port 8005 --tensor-parallel-size 4
```

### Generate MultiWOZ Conversations

```bash
cd conversation_generation
```

#### MultiWOZ Dataset

```bash
python generate_conversations_multiwoz_challenge.py \
    --agent_model_name "openai/gpt-4o-mini" \
    --user_model_name "openai/meta-llama/Llama-3.3-70B-Instruct" \
    --agent_api_base "default" \
    --agent_api_key "default" \
    --user_api_base "http://localhost:8005/v1" \
    --user_api_key "empty"
```

#### Tau-Bench Dataset

**Airline Domain:**
```bash
python generate_conversations_tau_bench.py \
    --agent_model_name "openai/gpt-4o-mini" \
    --user_model_name "openai/meta-llama/Llama-3.3-70B-Instruct" \
    --agent_api_base "default" \
    --agent_api_key "default" \
    --user_api_base "http://localhost:8005/v1" \
    --user_api_key "empty" \
    --domain airline
```

**Retail Domain:**
```bash
python generate_conversations_tau_bench.py \
    --agent_model_name "openai/gpt-4o-mini" \
    --user_model_name "openai/meta-llama/Llama-3.3-70B-Instruct" \
    --agent_api_base "default" \
    --agent_api_key "default" \
    --user_api_base "http://localhost:8005/v1" \
    --user_api_key "empty" \
    --domain retail
```

---

## 📊 Evaluating Goal Alignment

Evaluate the goal alignment of user simulators in generated conversations.

### Step 1: Start Judge Model

```bash
vllm serve Qwen/Qwen2.5-72B-Instruct --port 8006 --tensor-parallel-size 4
```

### Run Evaluation

```bash
cd eval


python evaluate_conversations.py \
    --file_path <insert file path...> \
    --output_file <insert output path..>
```

---

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{mehri2025goal,
  title={Goal alignment in llm-based user simulators for conversational ai},
  author={Mehri, Shuhaib and Yang, Xiaocheng and Kim, Takyoung and Tur, Gokhan and Mehri, Shikib and Hakkani-T{\"u}r, Dilek},
  journal={arXiv preprint arXiv:2507.20152},
  year={2025}
}
```