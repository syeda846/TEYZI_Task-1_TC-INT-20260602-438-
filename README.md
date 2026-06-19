# SUMMARIZER AI

An enterprise-grade, high-fidelity Document Summarization System developed as part of the **TEYZIX CORE Internship (Task 1)**. This application provides dual execution pipelines—**Extractive Algorithmic Analysis** (using frequency, TF-IDF, and custom structural heuristics) and **Abstractive Deep Learning Synthesis** (powered by sequence-to-sequence Transformer architectures)—wrapped in a production-ready, dark-themed premium graphical interface.

---

## Task Overview

The core objective of this project is to build an intelligent workspace that effectively processes long text streams, maps analytical sentence weights, and generates high-contrast summaries without state leaks or system cache collisions.

### Key Features
* **Dual-Engine Summarization:** Switch dynamically between analytical mathematical extraction and deep model synthesis.
* **Corpus Analytics Matrix:** Real-time metrics showing character counts, token frequency vectors, and sentence bounds.
* **Dual-View Validation:** A clean, light-grey card architecture providing side-by-side comparison of original texts and compiled AI summaries with strict high-contrast text rendering.
* **Robust Session Memory:** Zero-freeze background architecture that effortlessly flushes older buffers when new source documents (.txt / .pdf) are injected.

---

## System Architecture & File Structure

The project strictly follows function-based modular practices ensuring clean encapsulation:

```text
SUMMARIZER-AI/
├── app.py                     # Main application layer and production UI configuration
├── requirements.txt           # Active library dependency constraints
├── components/
│   ├── __init__.py
│   └── preprocessor.py        # Core processing systems, ranking matrices, and model weights
└── README.md                  # System deployment documentation (This file)