# Beginner setup, Git and deployment guide

Assumes Windows with **Python 3.11 or 3.12** and **VS Code** installed. (macOS/Linux notes are in brackets.)

## 1. Put the project on your D drive and open it

1. Unzip `student-performance-predictor.zip` into `D:\` so you get `D:\student-performance-predictor`.
2. Open VS Code → **File → Open Folder…** → choose that folder.
3. Open the terminal: **Terminal → New Terminal** (shortcut `` Ctrl+` ``).
   Check the prompt starts with `D:\student-performance-predictor>`. If it doesn't, type `D:` then
   `cd D:\student-performance-predictor`.

| Command | Meaning |
|---|---|
| `D:` | switch to the D drive |
| `cd folder` | change directory (enter a folder) |
| `dir` *(Linux/macOS: `ls`)* | list files |

## 2. Virtual environment (an isolated box for this project's libraries)

```powershell
python --version                 # should print 3.11.x or 3.12.x
python -m venv .venv             # creates the folder .venv
.venv\Scripts\Activate.ps1       # activates it (macOS/Linux: source .venv/bin/activate)
```
You should now see `(.venv)` at the start of the prompt. VS Code may ask "use this environment?" → **Yes**.

**Error "running scripts is disabled"** → run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
(Or use Command Prompt and `.venv\Scripts\activate.bat`.)

## 3. Install libraries

```powershell
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```
`-r` means "install everything listed in this file".

## 4. Run the pipeline (always from the project root folder)

```powershell
python -m src.eda       # prints a data summary and saves plots to reports\figures
python -m src.train     # trains 3 models, prints REAL metrics, saves models\*.joblib
pytest -q               # runs 8 automated tests
streamlit run app.py    # opens http://localhost:8501
```
`python -m src.train` means "run the module `train` inside package `src`". Use `-m` so imports work.
Stop Streamlit with `Ctrl+C`.

## 5. Git and GitHub

1. Install Git from https://git-scm.com and create a free account at https://github.com.
2. On GitHub: **New repository** → name `student-performance-predictor` → **Public** → do NOT tick "Add README" → Create.
3. In the VS Code terminal (one-time identity setup):
```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```
4. Upload the project:
```powershell
git init                                   # make this folder a Git repository
git add .                                  # stage all files (respecting .gitignore)
git status                                 # check: .venv must NOT be listed
git commit -m "Initial commit: student performance predictor"   # save a snapshot
git branch -M main                         # name the branch 'main'
git remote add origin https://github.com/YOUR-USERNAME/student-performance-predictor.git
git push -u origin main                    # upload (a browser login window may appear)
```
Later changes: `git add .` → `git commit -m "describe change"` → `git push`.

## 6. Deploy on Streamlit Community Cloud (free)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → *Deploy a public app from GitHub*.
3. Repository: `YOUR-USERNAME/student-performance-predictor` · Branch: `main` · Main file path: `app.py`.
4. (Advanced settings) choose Python 3.11 or 3.12.
5. Click **Deploy**. The first build takes a few minutes. Your URL looks like
   `https://<app-name>.streamlit.app` - copy it from the browser bar, put it in your README and CV.

## 7. Common errors and fixes

| Error | Cause → Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from the project root and use `python -m src.train`, not `python src/train.py`. |
| `ModuleNotFoundError: pandas` (or any library) | Environment not active or libs not installed → activate `.venv`, then `pip install -r requirements.txt`. |
| `streamlit` not recognised | Same as above; or use `python -m streamlit run app.py`. |
| Warning about scikit-learn version when loading the model | The pickle was made with another version. The app automatically retrains (≈1 min); or run `python -m src.train`. |
| Deployment: "installer returned a non-zero exit code" | A package in `requirements.txt` failed → read the log, check spelling, or try another Python version in Advanced settings. |
| Deployment: `FileNotFoundError: data/raw/student-mat.csv` | The CSV was not pushed. Check `git status`; make sure it is not in `.gitignore`. |
| App shows old code after a push | In the app menu click **Reboot app**. |
| `git push` rejected / authentication failed | Sign in via the browser prompt, or create a Personal Access Token on GitHub and use it as the password. |
| Port already in use | `streamlit run app.py --server.port 8502`. |
