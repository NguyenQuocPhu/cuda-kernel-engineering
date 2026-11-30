FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Một GPU → một worker. Không thêm --workers.
CMD ["python", "serve.py", "--host", "0.0.0.0", "--port", "8000"]
