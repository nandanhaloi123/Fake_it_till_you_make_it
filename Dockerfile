FROM node:22-slim

RUN apt-get update && apt-get install -y --no-install-recommends git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Replace with your agent tool if it's not Claude Code
RUN npm install -g @anthropic-ai/claude-code

WORKDIR /work
CMD ["bash"]