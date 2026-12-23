# Browser JupyterLab for simulation mode

Simulated GPU sessions (demo mode) open JupyterLite: JupyterLab whose Python (Pyodide) runs in the
visitor's browser, so a demo has a working notebook without GPUs or server memory. Real DGX sessions
never use this; they open JupyterLab in the NGC container through the session proxy.

`backend/Dockerfile.api` builds it from `contents/` plus `samples/datasets/*.csv` into `/app/static_lite`,
served at `/session-lite/`. Local build: `pip install jupyterlite-core jupyterlite-pyodide-kernel jupyter-server`
then `jupyter lite build --contents deploy/jupyterlite/contents --contents samples/datasets --output-dir backend/static_lite`.
