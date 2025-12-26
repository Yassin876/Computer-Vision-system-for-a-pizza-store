#  Pizza Hygiene Monitoring System

## Project Overview
This project is an AI-based system designed to monitor hygiene compliance during pizza preparation. It uses computer vision to track hands, tools, and ingredient areas to ensure proper food-handling procedures are followed.

## Problem Statement
In food preparation environments, hygiene violations (such as touching ingredients without tools) can lead to contamination. Manual supervision is inefficient and error-prone.

## Solution
An automated system that:
- Detects hands and scooper tools
- Monitors Regions of Interest (ROIs)
- Enforces a correct preparation workflow
- Flags hygiene violations in real time

## Workflow Logic
1. Hand enters **Protein ROI**
2. Protein is taken **using scooper only**
3. Hand exits Protein ROI
4. Hand enters **Pizza Area**
5. Protein is placed on pizza

Any deviation is considered a violation.

## Technologies Used
- Python
- OpenCV
- YOLO (Ultralytics)
- RabbitMQ
- FastAPI
- NumPy
- HTML / Web UI

## How to Run
1. Start RabbitMQ server
2. Run video sender service
3. Run detection & tracking service
4. Start FastAPI backend
5. Open the UI in browser

## Output
- Processed video with bounding boxes
- Violations highlighted in red
- Total violation count displayed

