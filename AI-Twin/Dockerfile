# Not used by the current deployment (a Gradio Space on ZeroGPU, see app.py and
# the README). Kept as a portable way to run the API on any container host:
# a Docker Space on a paid Hugging Face plan, Cloud Run, Render, etc.
FROM python:3.12-slim

# Hugging Face Docker Spaces run the container as user 1000.
RUN useradd --create-home --uid 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR $HOME/app

# Dependencies first, so this layer stays cached when only the code changes.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user data ./data
COPY --chown=user src ./src
ENV PYTHONPATH=$HOME/app/src

EXPOSE 7860
CMD ["uvicorn", "ai_twin.api:app", "--host", "0.0.0.0", "--port", "7860"]
