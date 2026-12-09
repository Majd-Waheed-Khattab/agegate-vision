# 🛡️ AgeGate Vision — Privacy-First Age & Gender Analytics API

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20GPU-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![CI](https://github.com/Majd-Waheed-Khattab/agegate-vision/actions/workflows/ci.yaml/badge.svg)

A production-structured computer vision service for **age-tier classification and gender estimation** with **Privacy-by-Design** controls. Built by combining **InsightFace (`buffalo_l`)** for robust face detection and **MiVOLO V2** (face + upper-body dual-input transformer) for high-accuracy age/gender estimation.

---

## ✨ Key Features

* **Dual-Stage Vision Pipeline:** Uses InsightFace (`SCRFD` via `buffalo_l`) for face detection and extracts both face and estimated upper-body crops to feed into `MiVOLO V2`.
* **Privacy-by-Design Modes:**
  * `minors_only` *(Default)*: Automatically applies adaptive Gaussian blur to faces estimated under the configured age limit.
  * `all_faces`: Anonymizes all detected faces while preserving aggregate analytics.
  * `none`: Raw annotated output for internal debugging.
* **Three-Tier Risk Classification:** Categorizes detections into `MINOR` (`< age_limit`), `CHECK` (borderline buffer, e.g., `18–20`), and `ADULT` (`> 20`).
* **REST API & Interactive Docs:** Built with **FastAPI** and **Pydantic** validation, returning either structured JSON (`/analyze`) or annotated JPEG images (`/analyze/image`).
* **Lightweight Audit Logging:** Persists aggregate scan metrics (counts, latency, privacy mode) in **SQLite** without storing raw user images or face crops.
* **Cloud & Offline-First Flexibility:** Loads models automatically from Hugging Face Hub or runs 100% offline from local weights via `.env` configuration.
* **Containerized & Tested:** Includes `Dockerfile`, `pytest` unit tests, and **GitHub Actions CI**.

---

## 🏗️ System Architecture

```text
Input Image (API / Streamlit UI)
        │
        ▼
Preprocess (Grayscale/BGRA normalization, max-width resize)
        │
        ▼
InsightFace (buffalo_l) ──► Face Bounding Boxes + Confidence
        │
        ▼
Face & Upper-Body Crop Extraction
        │
        ▼
MiVOLO V2 (PyTorch) ──► Estimated Age & Gender
        │
        ▼
Age-Tier Classifier (MINOR / CHECK / ADULT)
        │
        ├──► Privacy Renderer (Adaptive Gaussian Blur + Annotations) ──► JPEG / UI
        └──► SQLite StorageManager (Zero-Image Audit Metrics) ──► GET /logs

        ---

## 📸 Live Demo (`minors_only` Privacy Mode)

![AgeGate Vision Demo](assets/demo.jpeg)

> *In `minors_only` mode, faces estimated under the configured age threshold are automatically blurred in real time, while adult faces remain visible and only aggregate metrics are logged to SQLite.*