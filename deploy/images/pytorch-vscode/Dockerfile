# PyTorch + VS Code in the browser (code-server behind JupyterLab at /session/<code>/vscode/).
ARG NGC_TAG=26.11
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}-py3
ARG CODE_SERVER_VERSION=4.96.4
RUN curl -fsSL https://github.com/coder/code-server/releases/download/v${CODE_SERVER_VERSION}/code-server_${CODE_SERVER_VERSION}_amd64.deb -o /tmp/cs.deb \
 && apt-get install -y /tmp/cs.deb && rm /tmp/cs.deb \
 && pip install --no-cache-dir jupyter-server-proxy jupyter-vscode-proxy
# jupyter-vscode-proxy registers /vscode/ inside the Jupyter server, so the session proxy reaches it with the same auth.
