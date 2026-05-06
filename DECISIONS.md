# Technical Decisions

## Why Prefect Over Airflow

Airflow is the industry standard for workflow orchestration but it requires a separate server, database, and significant setup overhead. For a portfolio project demonstrating pipeline concepts, Prefect is the better choice because it runs with zero infrastructure. You just decorate your Python functions with @task and @flow and it handles scheduling, logging, and error tracking. The concepts transfer directly to Airflow — task dependencies, retries, logging — but Prefect lets me focus on the pipeline logic instead of DevOps setup.

## Why Synthetic Data Instead of a Real API

I used synthetic stock data that mimics real price patterns instead of connecting to a live API for two reasons. First, free market data APIs have strict rate limits that would make the pipeline unreliable for demos. Second, I wanted anyone who clones the repo to be able to run the pipeline immediately without signing up for API keys. The pipeline architecture is identical to what a real API connection would look like — swap the synthetic data function for a real API call and everything else works unchanged.

## Why Random Forest for Stock Prediction

Stock prediction is notoriously difficult and no model consistently beats the market. I chose Random Forest because the goal of this project is to demonstrate the pipeline, not to build a profitable trading system. Random Forest handles the technical indicator features well, trains quickly, and provides interpretable feature importance. In production, you would likely ensemble multiple models and add more sophisticated features.

## Time-Based Splitting

This was a deliberate choice that I want to highlight because most portfolio projects get this wrong. With time series data, random train-test splits create data leakage. If you randomly assign rows to train and test, the model can train on data from June and test on data from March — it is literally seeing the future. I split chronologically: first 80% of data for training, last 20% for testing. This gives a realistic estimate of how the model would perform on genuinely unseen future data.

## Monitoring Design

I implemented two types of monitoring because they catch different failure modes. Data drift detection catches changes in the input data — for example, if market volatility suddenly spikes, the feature distributions shift and the model may no longer be reliable. Performance monitoring catches model degradation directly by evaluating predictions against actual outcomes. Together they provide comprehensive coverage.

## Alert Severity Levels

I used two severity levels: HIGH for model performance degradation and MEDIUM for data drift. The reasoning is that performance degradation means the model is actively making worse predictions and needs immediate attention. Data drift is a leading indicator — the data has changed but the model might still be performing adequately. This mirrors how production alert systems work at companies where not every alert warrants the same urgency.

## What Makes This Production-Ready vs What Is Missing

What is production-ready: the pipeline architecture with clear stage separation, time-based data splitting, automated monitoring and alerting, metrics history tracking, and a monitoring dashboard.

What is missing for true production: scheduled automated runs, real database instead of CSV files, containerization with Docker, CI/CD with GitHub Actions, Slack or email alert delivery, and model versioning with MLflow. I am aware of these gaps and they are documented as future improvements in the README.