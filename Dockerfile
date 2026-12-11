FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY . .
EXPOSE 8000 8501
# default: inference API.  Dashboard: docker run -p 8501:8501 <image> streamlit run app.py --server.address 0.0.0.0
CMD ["uvicorn", "deploy.api:app", "--host", "0.0.0.0", "--port", "8000"]
