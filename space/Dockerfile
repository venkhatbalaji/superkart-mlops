# Optional Dockerfile (HF Spaces can run without it for Streamlit SDK, but rubric asks for it)
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py app.py
COPY configs.json configs.json

ENV PORT=7860
EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
