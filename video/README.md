# The overview video

![A 19-second preview](../docs/images/video-preview.gif)

**[⬇ Download agent-rag-evals-overview.mp4](agent-rag-evals-overview.mp4?raw=true)** (6.9 MB) · [captions (.srt)](agent-rag-evals-overview.srt)

A silent, captioned walk through everything in this repo, in the order you would learn it. You can follow it with no sound,
no setup and no prior knowledge of LangChain. Pause whenever you want to read longer.

> **Playing it.** GitHub cannot preview a video this large (it only offers the download), so save the file and open it in any
> player, or clone the repo and double-click it. To watch it **inside a web page**, turn on GitHub Pages for the repo
> (see [Publish it as a website](../README.md#optional-publish-it-as-a-website)): the landing page then plays the video with clickable chapters.

| | |
| --- | --- |
| Length | 4 min 12 s, in 8 chapters |
| Picture | 1920 × 1080, 30 fps |
| Sound | None. The words are captions burned into the picture, and the same text is in the `.srt` file |
| Size | about 7 MB |
| Made with | [Manim Community Edition](https://www.manim.community/) 0.22.1. The source is in this folder |

![The eight chapters](../docs/images/video-storyboard.png)

## Chapters

| # | Chapter | Starts | The idea | Read the details |
| --- | --- | --- | --- | --- |
| 0 | Title | 0:00 | Build an agent that answers from a document, then measure whether you can trust it | [README](../README.md) |
| 1 | Why this project? | 0:11 | A plain LLM guesses. An agent that searches the document can answer from it | [Getting started](../docs/getting-started.md) |
| 2 | LangChain vs LangGraph | 0:36 | One ready-made loop, or a flow you draw with shared state | [LangChain vs LangGraph](../docs/langchain-vs-langgraph.md) |
| 3 | Preparing the document | 1:05 | Load, split into overlapping chunks, embed, store | [The RAG agent](../docs/rag-agent.md) |
| 4 | Asking a question | 1:29 | Agentic RAG, message by message, then a real run | [The RAG agent](../docs/rag-agent.md) |
| 5 | Memory | 2:21 | A checkpointer plus a thread id. RAM forgets on restart, a database does not | [Memory and persistence](../docs/memory-and-persistence.md) |
| 6 | Is it grounded? | 2:43 | Check an answer claim by claim. Faithfulness is 2 of 3 here | [Grounding](../docs/grounding.md) |
| 7 | Evals | 3:11 | The harness, why one average hides a regression, and how to diagnose a failure | [Agent evals](../docs/agent-evals.md) |
| 8 | Recap and next steps | 3:53 | What exists today, what is designed but not built, where to start | [README](../README.md) |

## One colour, one meaning

The same colour means the same thing in every chapter, so you learn the vocabulary once.

| Colour | Means |
| --- | --- |
| Blue | The LLM or the agent |
| Orange | Documents, retrieval and tools |
| Purple | LangGraph and shared state |
| Teal | Memory and storage |
| Green | Grounded, or a pass |
| Red | A failure |
| Yellow | Questions and highlights |

## Rebuild it

You need **Python 3.11 or newer**. LaTeX is not needed, and neither is a system ffmpeg (Manim ships its own).

```powershell
cd video
python -m venv .venv
.venv\Scripts\Activate.ps1                  # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
$env:PYTHONUTF8 = "1"                       # Windows only

manim -ql agent_rag_evals.py FullVideo      # quick draft: 480p, 15 fps, a few minutes
manim -qh --fps 30 agent_rag_evals.py FullVideo   # final: 1080p, 30 fps, about 10 minutes
manim -ql agent_rag_evals.py Ch4Ask         # just one chapter
```

Output goes to `video/media/` (git-ignored), for example `media/videos/agent_rag_evals/480p15/FullVideo.mp4`. The `.srt`
file is written next to it. Add `--save_sections` to also get one clip per chapter.

The scene classes are `FullVideo` (everything) and one per chapter: `Ch0Title`, `Ch1Problem`, `Ch2Stack`, `Ch3Ingest`,
`Ch4Ask`, `Ch5Memory`, `Ch6Grounding`, `Ch7Evals` and `Ch8Recap`.

### How the code is organised

| File | What is in it |
| --- | --- |
| [`style.py`](style.py) | The palette, fonts and small building blocks (cards, arrows, chips, icons), plus `say()` for captions |
| [`agent_rag_evals.py`](agent_rag_evals.py) | One function per chapter (`ch_problem`, `ch_stack`, …), the `CHAPTERS` list and the scene classes |

To change what the video says, edit the text passed to `say(scene, "line one|line two", …)`, where `|` is a line break, and
render again. `say()` does three things for you: it swaps the caption without overlap, it **keeps each caption on screen long
enough to read** (at least 0.7 s plus 1 s per 16 characters, so a longer sentence automatically holds longer), and it writes
the same text to the `.srt` with the exact time it was visible.

Fonts: it uses Segoe UI and Consolas when installed, then falls back to Inter, Helvetica, Arial, DejaVu Sans and the system
monospace font, so it also renders on macOS and Linux. Fonts differ a little, so the layout may shift by a few pixels.

### How the committed files were made

The 1080p render was re-encoded to a smaller file, and the preview images were cut from it
(`ffmpeg` is the binary that comes with `imageio-ffmpeg`, or any recent build):

```powershell
ffmpeg -i media/videos/agent_rag_evals/1080p30/FullVideo.mp4 -c:v libx264 -preset slow -crf 26 -pix_fmt yuv420p -movflags +faststart -an agent-rag-evals-overview.mp4
```

The animated preview picks eight 2.4-second windows (one per chapter), scales them to 800 px wide at 12 frames per second
and builds a 256-colour palette. The storyboard is nine frames from the same file in a 3 × 3 grid.
