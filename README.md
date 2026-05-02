\# Advanced ML Continuous Delivery



\## Project Overview

This project implements a sentiment analysis API with a complete CI/CD pipeline using GitHub Actions and Docker.



\## Model

\- \*\*Type:\*\* Sentiment Analysis (Negative/Neutral/Positive)

\- \*\*Base Model:\*\* RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest)



\## API Endpoints

\- `POST /predict` - Single text sentiment analysis

\- `POST /batch` - Batch text sentiment analysis  

\- `GET /health` - Service health check



\## Quick Start

```bash

docker run -p 5000:5000 cmreyes2026/advanced-ml-cd:latest

