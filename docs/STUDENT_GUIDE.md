# Student guide: using DSU's GPUs

## 1. Ask for a GPU

1. Sign in to AI Factory and open **Request GPU**.
2. Choose what you will run (Deep Learning, LLM Fine-Tuning, Computer Vision…). The page recommends a GPU size and says whether one is free now.
3. Pick an **environment** (PyTorch is a good default; it already has CUDA, PyTorch, JupyterLab, NumPy, Pandas, scikit-learn and Matplotlib).
4. Pick the **allocation**:
   - *Shared GPU (MIG slice)*: a hardware-isolated piece of a B200 with its own memory. Right for most coursework.
   - *Exclusive GPU*: a whole GPU for you.
   - *CPU only*: for data preparation.
   Larger options appear if your quota allows them.
5. Set how many hours you need and, if it is for a project, the project. Press **Request GPU and start environment**.

If nothing is free, your request waits in the queue and starts by itself when a GPU frees up.

## 2. Work in JupyterLab

On **My GPU sessions**, your session shows the GPU you got, its environment, start and end time, and buttons:

| Button | What it does |
|---|---|
| Open JupyterLab | your notebook server, only for you |
| Open Terminal | a shell in your container |
| Open VS Code | in environments that include it (PyTorch + VS Code) |
| Restart | restarts the container; your files stay |
| Extend 1 hour | up to your per-session limit |
| View GPU metrics | GPU use over the last hour |
| Stop and release GPU | ends the session and frees the GPU for others |

Save your work under `/workspace`: it is your personal storage and survives sessions. A project's shared folder is `/workspace/project`. Check your GPU with `nvidia-smi` in the terminal: you see only the device you were given.

## 3. Idle sessions stop by themselves

GPUs are shared by the whole university. If for **30 minutes** your session has no GPU work, no running notebook cell, no registered job and no activity from you, you get a notification, and 5 minutes later the session stops and the GPU is released. Your files stay.

Running a long training script? Register it so the session is never treated as idle (see the snippet in `docs/ORCHESTRATION.md` §5), or ask your faculty member for an idle exemption.

## 4. Your usage

**Usage & billing → My usage** shows your sessions, GPU-hours and credits for each month, with CSV or Excel download. A whole GPU for one hour is 1 GPU-hour; a MIG slice counts as its share of a GPU. Time counts while the GPU is held, whether or not you use it, so stop sessions you no longer need.

Your quota (GPU-hours left, sessions, GPUs and hours per session) is at the top of **My GPU sessions**. Your faculty member or an administrator can raise it.

## 5. Rules

- One environment is yours alone: never share your AI Factory password or JupyterLab tab.
- Do not try to reach other users' sessions, files or GPUs; attempts are refused and logged.
- Large datasets belong in `/workspace` or project storage, not in notebooks.
