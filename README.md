# GDE-ML-Artifacts

Hands-on conference talks, Google ADK + MCP workshops, TorchTPU inference/kernel showcases, live local demos, and Colab notebooks for Google's Gemini & Gemma models — built for GDE talks and train-the-trainer sessions by [Rabimba Karanjai](https://rabimba.fyi).

**Browse the portal:** [rabimba.github.io/GDE-ML-Artifacts](https://rabimba.github.io/GDE-ML-Artifacts/) &nbsp;|&nbsp; **Talks hub:** [rabimba.github.io/GDE-ML-Artifacts/talks/](https://rabimba.github.io/GDE-ML-Artifacts/talks/)

> **Legacy URL compatibility:** Top-level [`404.html`](404.html) automatically redirects older bookmarks (for example `/KubeCon26/...` or root `.ipynb` paths) to their new `talks/`, `notebooks/`, and `demos/` destinations while preserving query strings and `#slide-N` hashes.

---

## 📁 Repository Structure

```text
GDE-ML-Artifacts/
├── index.html          # Landing page portal (talks, blogs, demos, notebooks)
├── 404.html            # GitHub Pages legacy URL redirector
├── talks/              # Conference talks, workshop kits & live stage stacks
├── notebooks/          # Categorized Colab notebooks (gemma, function-calling, multimodal, quickstarts)
├── demos/              # Standalone multi-agent ADK CLI/Streamlit app & HTML visualizer
└── torch-tpu/          # Cloud TPU / TorchTPU sprint labs, AutoKernel, showcase decks & blog
```

---

## 🎤 Talks & Workshop Kits

| Talk / Workshop | Interactive Deck | Source & Artifacts |
| :--- | :--- | :--- |
| **Build an Agentic AI App with Google ADK & Gemini** *(DeepStation AI × AICamp @ Miami Dade College, Dec 8, 2026 — [codelab](https://codelabs.developers.google.com/codelabs/cloud-run/build-streamlit-rag-agent-google-adk-cloud-run))* | [18-Slide Deck](https://rabimba.github.io/GDE-ML-Artifacts/talks/Coffee-Recommendation-Agent-Miami/slides/index.html) · [Companion Hub](https://rabimba.github.io/GDE-ML-Artifacts/talks/Coffee-Recommendation-Agent-Miami/) | [`talks/Coffee-Recommendation-Agent-Miami/`](talks/Coffee-Recommendation-Agent-Miami/) — Local Ollama `gemma4:latest` + ADK + Streamlit behind-the-scenes live console + FastAPI Cloud Run twin + COSINE vector hot-add |
| **Defeating the Prefix-Cache Penalty (KubeCon 2026)** *(KV-Aware Routing & Disaggregated Serving on GKE)* | [14-Slide Deck](https://rabimba.github.io/GDE-ML-Artifacts/talks/KubeCon26/slides/index.html) | [`talks/KubeCon26/`](talks/KubeCon26/) — Go GAIE `ext_proc` router, ZeroMQ radix indexer, GKE TPU v6e YAML, digital twin & [blog](talks/KubeCon26/blog/kubecon26-fleetkv.md) |
| **Location Intelligence ADK Agent** *(MCP servers for BigQuery & Google Maps — [codelab](https://codelabs.developers.google.com/adk-mcp-bigquery-maps))* | [39-Slide Deck](https://rabimba.github.io/GDE-ML-Artifacts/talks/Location-Intelligence-ADK-MCP-Workshop/) | [`talks/Location-Intelligence-ADK-MCP-Workshop/`](talks/Location-Intelligence-ADK-MCP-Workshop/) — PPTX, speaker console, facilitator runbook |
| **Command and Control** *(Orchestrate app development with Gemini & MCP — [codelab](https://codelabs.developers.google.com/gemini-mcp-agy))* | [33-Slide Deck](https://rabimba.github.io/GDE-ML-Artifacts/talks/Command-and-Control-Gemini-MCP-Workshop/) | [`talks/Command-and-Control-Gemini-MCP-Workshop/`](talks/Command-and-Control-Gemini-MCP-Workshop/) — PPTX, speaker console, facilitator runbook |
| **TorchTPU Full-Stack Inference Showcase & Cloud Next Plan** | [Workshop Deck](https://rabimba.github.io/GDE-ML-Artifacts/torch-tpu/TorchTPU-FullStack-Showcase-Workshop/) · [PayPal Showcase](https://rabimba.github.io/GDE-ML-Artifacts/torch-tpu/PayPal-TorchTPU-Showcase-Deck/) | [`torch-tpu/`](torch-tpu/) — AutoKernel, Pallas fusion, [Cloud Next Lightning Talk Plan](torch-tpu/CloudNext-Expo-Lightning-Talk/EXPO_LIGHTNING_TALK_PLAN.md), and [sprint blog](torch-tpu/blog/tpu-sprint-torchtpu-blogpost.md) |

---

## 🤖 Interactive Demos

- [`demos/ADK/`](demos/ADK/) ([Showcase](https://rabimba.github.io/GDE-ML-Artifacts/demos/ADK/)) — Multi-agent trip planner (`google-adk` + `gemini-2.5-flash`) with router + `SequentialAgent` / `LoopAgent` / `ParallelAgent` workflows and CLI/Streamlit frontends.
- [`demos/adk-agents/`](demos/adk-agents/) ([Visualizer](https://rabimba.github.io/GDE-ML-Artifacts/demos/adk-agents/)) — Interactive browser visualizer for Google ADK agent architectures and workflow patterns.

---

## 📓 Notebooks (`notebooks/`)

All Gemini notebooks have been modernized to `google-genai` and `gemini-2.5-flash` / `gemini-2.5-pro`.

### 💎 Gemma (`notebooks/gemma/`)
- [`[Gemma_1]Common_use_cases.ipynb`](notebooks/gemma/%5BGemma_1%5DCommon_use_cases.ipynb) — Prompting patterns with Gemma ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/gemma/%5BGemma_1%5DCommon_use_cases.ipynb))
- [`[Gemma_2]Deploy_in_Vertex_AI.ipynb`](notebooks/gemma/%5BGemma_2%5DDeploy_in_Vertex_AI.ipynb) — Deploying Gemma to a Vertex AI endpoint ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/gemma/%5BGemma_2%5DDeploy_in_Vertex_AI.ipynb))
- [`[Gemma3n]_Speakwise_Conference_Talk_Feedbacker.ipynb`](notebooks/gemma/%5BGemma3n%5D_Speakwise_Conference_Talk_Feedbacker.ipynb) — Multimodal presentation feedback with Gemma 3n ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/gemma/%5BGemma3n%5D_Speakwise_Conference_Talk_Feedbacker.ipynb))

### 🛠️ Function Calling & Structured Output (`notebooks/function-calling/`)
- [`function_calling_python_quickstart.ipynb`](notebooks/function-calling/function_calling_python_quickstart.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/function-calling/function_calling_python_quickstart.ipynb))
- [`intro_function_calling.ipynb`](notebooks/function-calling/intro_function_calling.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/function-calling/intro_function_calling.ipynb))
- [`Gemini_Function_Calling_Example_with_Array_Outputs.ipynb`](notebooks/function-calling/Gemini_Function_Calling_Example_with_Array_Outputs.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/function-calling/Gemini_Function_Calling_Example_with_Array_Outputs.ipynb))
- [`Gemini_Function_Calling_for_Structured_Data_Responses.ipynb`](notebooks/function-calling/Gemini_Function_Calling_for_Structured_Data_Responses.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/function-calling/Gemini_Function_Calling_for_Structured_Data_Responses.ipynb))
- [`structured_data_extraction.ipynb`](notebooks/function-calling/structured_data_extraction.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/function-calling/structured_data_extraction.ipynb))

### 🎬 Multimodal: Video, Audio & ArXiv (`notebooks/multimodal/`)
- [`Arxiv_Reader.ipynb`](notebooks/multimodal/Arxiv_Reader.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/multimodal/Arxiv_Reader.ipynb))
- [`Ask_Arxiv.ipynb`](notebooks/multimodal/Ask_Arxiv.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/multimodal/Ask_Arxiv.ipynb))
- [`Audio.ipynb`](notebooks/multimodal/Audio.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/multimodal/Audio.ipynb))
- [`Gemini_Video_Explain.ipynb`](notebooks/multimodal/Gemini_Video_Explain.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/multimodal/Gemini_Video_Explain.ipynb))
- [`Video_Prompt.ipynb`](notebooks/multimodal/Video_Prompt.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/multimodal/Video_Prompt.ipynb))

### 🚀 Quickstarts & Handouts (`notebooks/quickstarts/`)
- [`Gemini101_BuildWithAI_DNV.ipynb`](notebooks/quickstarts/Gemini101_BuildWithAI_DNV.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/quickstarts/Gemini101_BuildWithAI_DNV.ipynb))
- [`Story_Writing.ipynb`](notebooks/quickstarts/Story_Writing.ipynb) ([Colab](https://colab.research.google.com/github/rabimba/GDE-ML-Artifacts/blob/main/notebooks/quickstarts/Story_Writing.ipynb))
- [`Workshop.pdf`](notebooks/quickstarts/Workshop.pdf) — Reference GDSC slide deck PDF
