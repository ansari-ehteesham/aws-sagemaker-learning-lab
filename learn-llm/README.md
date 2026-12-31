# Learn LLMs from zero: a Jupyter workbook

For someone who knows basic Python and school arithmetic. No advanced maths or coding needed.

## The lectures

| File | Topic | Memory hook |
|---|---|---|
| `00_start_here` | Setup check, Python warm-up | |
| `01_guess_the_next_word` | What an LLM is | Guess the next word |
| `02_words_to_numbers` | Tokens | Every word gets a roll number |
| `03_words_on_a_map` | Embeddings, dot product | Similar words live close together |
| `04_a_tiny_brain` | Neurons, layers, matrices | Multiply, add, switch |
| `05_scores_to_percentages` | Softmax, temperature, sampling | Scores to percentages |
| `06_measuring_surprise` | Loss | Loss = surprise |
| `07_walking_downhill` | Gradient descent | Slope, small step, repeat |
| `08_tota_learns` | Training your first language model | Guess, measure, nudge, repeat |
| `09_looking_back` | Attention | Who should I listen to? |
| `10_the_transformer_block` | Positions, heads, shortcuts, layer norm | Talk, then think |
| `11_build_a_mini_gpt` | A real GPT in PyTorch | Same recipe, small size |
| `12_from_tota_to_chatgpt` | Fine-tuning, LoRA, SageMaker | Bigger, then polished |

Solutions are in the `answers` folder. Try first, then look.

## Folder setup (Windows, one time only)

You use `uv`, a tool that installs Python libraries for one project without touching the others. Everything runs on your laptop, so it costs nothing on AWS.

**1. Open PowerShell and go to this folder.** The quotes are needed because of the space in the path.

```powershell
cd "D:\Project\AWS Sagemaker\learn-llm"
```

**2. Make it a uv project.** This creates a small file called `pyproject.toml`, which lists the libraries.

```powershell
uv init --bare --no-workspace
```

If PowerShell says that `uv` is not recognised, install it first with the command from the [uv website](https://docs.astral.sh/uv/getting-started/installation/), then open a new PowerShell window.

**3. Install the libraries for lectures 0 to 10.**

```powershell
uv add jupyterlab numpy matplotlib
```

| Library | Why |
|---|---|
| jupyterlab | Opens the notebooks in your browser |
| numpy | Maths on many numbers at once |
| matplotlib | Draws charts |

**4. Start Jupyter.** Your browser opens by itself. Double-click `00_start_here.ipynb`.

```powershell
uv run jupyter lab
```

**5. Before Lecture 11 only: install PyTorch.** It is a big download, so do it on good Wi-Fi.

```powershell
uv add torch
```

If Jupyter is already open, choose Kernel → Restart Kernel after this step.

## Every day after that

```powershell
cd "D:\Project\AWS Sagemaker\learn-llm"
uv run jupyter lab
```

To stop: save with `Ctrl + S`, close the browser tab, then press `Ctrl + C` in PowerShell.

## Your folder will look like this

```text
learn-llm
├── README.md               this file
├── pyproject.toml          made by step 2
├── uv.lock                 made by step 3 (exact versions)
├── .venv                   made by step 3 (the libraries, never edit it)
├── 00_start_here.ipynb
├── 01_guess_the_next_word.ipynb
├── ...
├── 12_from_tota_to_chatgpt.ipynb
└── answers                 one answer notebook per lecture
```

## Jupyter in one minute

| Do this | To |
|---|---|
| `Shift + Enter` | Run the cell and go to the next |
| `Esc`, then `B` | Add a new cell below |
| `Ctrl + S` | Save |
| Kernel → Restart Kernel and Run All Cells | Start fresh when something is confusing |

A `[*]` beside a cell means that it is still running.

## If something goes wrong

| Message | Meaning and fix |
|---|---|
| `NameError: name 'x' is not defined` | You skipped an earlier cell. Run the cells from the top |
| `ModuleNotFoundError` | A library is missing. Do step 3 (or step 5 for `torch`) |
| `KeyError: 'pizza'` | That word is not in the vocabulary |
| `IndentationError` | The spaces at the start of a line are wrong |

## A study rhythm that works

1. Say the previous lecture's memory hook aloud.
2. Do the worked example on paper.
3. Run the code, guessing each output first.
4. Do the quiz and tasks, then check the answers.
5. Write three lines in a notebook: what I learned, what confused me, one question.
