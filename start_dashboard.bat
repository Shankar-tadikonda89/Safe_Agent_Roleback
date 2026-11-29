@echo off
cd /d "D:\Capstone Project"
start "Capstone Streamlit Dashboard" "D:\Capstone Project\.venv\Scripts\python.exe" -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
exit