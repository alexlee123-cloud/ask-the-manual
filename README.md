# Ask the Manual

**An AI assistant that answers maintenance questions from equipment manuals and cites the exact page each answer came from.**

A technician asks *"How often should I grease the lathe chuck?"* and gets the answer (weekly) with a citation like *Haas Lathe Operator's Manual (NGC, 2023), PDF p. 155*. When the manuals don't cover a question, the assistant says so instead of guessing, because a made-up spec on a shop floor can hurt someone.

> Status: complete course project (CSC5015 Advanced AI, Concordia University Wisconsin, December 2026). Answers from the Haas mill and lathe operator's manuals and the OSHA lockout/tagout documents, about 1,100 PDF pages. The correct page is among the 8 excerpts the app retrieves for 97% of the 36 answerable test questions.

## Why

Maintenance teams lose time searching hundred-page PDF manuals for one procedure or spec, and tribal knowledge leaves when experienced techs retire. Ask the Manual applies retrieval-augmented generation (RAG) to that problem and measures how reliable the answers are, rather than just demoing a chatbot.

It pairs with predictive maintenance: a model predicts *which* machine is likely to fail, and this assistant tells the tech *how* to fix it.

## How it works

![Architecture: manuals are split into page-tagged chunks and indexed twice (vector and keyword); a question goes through hybrid search, Claude answers from the top 8 excerpts with citations](docs/images/figure-1-architecture.png)

1. **Ingest** (`src/atm/ingest.py`): extracts text page by page (PDF) or section by section (HTML/Markdown), skips table-of-contents pages, and splits the text into overlapping ~1,500-character chunks that remember their manual, page and machine family.
2. **Retrieve** (`src/atm/retrieve.py`): hybrid search. A local Chroma vector store finds chunks with similar *meaning*; a BM25 keyword index finds chunks with the same *words* (button names like `[OFFSET]`, codes like `G28`, values like `120 psi`). The two ranked lists are merged with reciprocal rank fusion. If the question names one machine ("the lathe", "a VF-2 mill"), the search is limited to that machine's manual plus the safety documents, because the Haas mill and lathe manuals share many near-identical pages.
3. **Answer** (`src/atm/answer.py`): sends the 8 numbered excerpts to Claude with instructions to answer only from them, cite every fact, keep safety warnings, and reply "not found" when the excerpts don't answer the question.
4. **Evaluate** (`eval/run_eval.py`): scores retrieval hit rate, answer accuracy and correct abstentions on a question set with known answers.

No model is trained. The manuals and both indexes stay on your computer; only the question and the 8 excerpts are sent to the Claude API.

## Quick start

```bash
git clone https://github.com/alexlee123-cloud/ask-the-manual
cd ask-the-manual
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env    # add ANTHROPIC_API_KEY, and ATM_MANUALS_DIR = the folder with your manual PDFs
streamlit run app.py    # opens in the browser; click "Build index" the first time
```

If `streamlit` isn't found or runs from the wrong Python (common when Anaconda's `base` environment is active), make sure `.venv` is activated and run `python -m streamlit run app.py` instead.

If an answer comes back "not found", open **Show the excerpts** under it to see what search returned, and check that the sidebar lists your manuals rather than the CP-200 sample.

The first index build reads about 1,100 PDF pages and downloads the embedding model (about 80 MB), so it takes a few minutes. After that the index is saved in `index/` and the app starts right away. Click **Rebuild index** after adding or removing manuals.

Command-line versions of the same steps:

```bash
python -m atm.ingest                                 # build the index from ATM_MANUALS_DIR
python -m atm.cli "How often should I grease the lathe chuck?"
python -m atm.ingest --samples                       # or index only the small fictional sample manual
```

## Manuals

The prototype answers from four documents (official links in `manuals.yaml`):

| Manual | Machine | Pages |
| --- | --- | --- |
| Haas Mill Operator's Manual (NGC, 2022) | Haas mill | 544 |
| Haas Lathe Operator's Manual (NGC, 2023) | Haas lathe | 532 |
| OSHA 3120: Control of Hazardous Energy (Lockout/Tagout) | Safety | 45 |
| 29 CFR 1910.147: The Control of Hazardous Energy | Safety | 13 |

Manuals are copyrighted, so this repo stores links to them, never the files. Download them, put them in one folder, and set `ATM_MANUALS_DIR` in `.env`. Any file names work: `manuals.yaml` recognizes each manual by words in its file name (`match`) and gives it a proper title and machine family. `python scripts/download_manuals.py` can also fetch them into `data/manuals/` where the publisher allows it.

Citations use the **page of the PDF file** ("PDF p. 126"), so typing that number into a PDF viewer jumps to the source. The number printed on the manual page can differ.

The sidebar can limit a search to one machine (for example only the lathe manual), since the Haas mill and lathe manuals share many sections.

## Evaluation

```bash
python eval/run_eval.py --retrieval-only   # free, search quality only
python eval/run_eval.py                    # full run with Claude
```

`eval/questions-manuals.csv` has 44 questions about the real manuals: 36 answerable (6 mill only, 7 lathe only, 9 in both Haas manuals, 14 lockout/tagout) with the expected answer and the PDF page(s) that contain it, and 8 the manuals don't cover (prices, other brands, machining feeds and speeds) to test that the assistant says "not found".

```bash
python eval/run_eval.py --retrieval-only --questions eval/questions-manuals.csv --k 8          # final search
python eval/run_eval.py --retrieval-only --questions eval/questions-manuals.csv --k 8 --mode vector --no-auto-machine   # Week 4 baseline
python eval/run_eval.py --questions eval/questions-manuals.csv --k 8                          # full run with Claude (about 44 API calls)
```

Each run saves a per-question CSV in `eval/results/`.

### Results (2026-12-08)

Retrieval hit rate = share of the 36 answerable questions where an expected page is among the top k excerpts.

| Search | k=1 | k=3 | k=5 | k=8 (app default) | k=10 |
| --- | --- | --- | --- | --- | --- |
| Vector only (Week 4 prototype) | 53% | 72% | 81% | 86% | 92% |
| Vector + machine detection | 53% | 75% | 83% | 89% | 92% |
| Hybrid (vector + BM25) | 58% | 81% | 92% | 97% | 97% |
| **Hybrid + machine detection (final)** | 58% | 83% | 92% | **97%** | 97% |

![Hit rate by k: the final search beats the vector-only prototype at every k, 97% vs 86% at k=8](docs/images/figure-2-hit-rate-by-k.png)

Keyword search made the biggest difference: exact terms such as `[F4]`, `120 psi` or `pull stud` are easy for BM25 and easy to miss for a small embedding model. The one remaining miss at k=8 ("Can I use chuck jaw extensions on the lathe?") is a single row in a table of warning symbols that no search method ranked highly.

![Hit rate by manual at k=8](docs/images/figure-3-hit-rate-by-manual.png)

Answer accuracy and correct "not found" rate come from the full run with Claude (`python eval/run_eval.py --questions eval/questions-manuals.csv --k 8`).

Limits of this evaluation: 44 questions written by the developer from the manuals, so they are not a random sample of real shop-floor questions; answer accuracy is checked by a keyword match, which can miss a correct answer phrased differently.

## Limitations

- Reads PDF text only: diagrams, photos and tables drawn as images are not read.
- Only covers the indexed manuals. It is a lookup aid, not a substitute for a qualified technician, the full manual, or your site's written lockout/tagout procedures.
- Haas operator's manuals cover operation, not the full service manual (no repair procedures beyond what the operator's manual includes).
- Each question is answered on its own; follow-up questions don't see the previous answer.
- Needs an internet connection and an Anthropic API key for the answer step.

## Future work

- Add a machine's service manual and a second brand to test adding equipment without code changes.
- Read tables and figures (OCR or a vision model) so decal tables and diagrams can be cited.
- Run an open-weight model locally (for shops that can't send text to a cloud API) and compare accuracy.
- Collect real questions from maintenance techs to replace the developer-written test set.

## Tests

```bash
pytest
```

The tests run offline with a stand-in embedding and a fake API client.

## Configuration

Environment variables (or `.env`): `ANTHROPIC_API_KEY`, `ATM_MODEL` (default `claude-opus-5-5`), `ATM_EFFORT` (default `low`), `ATM_MANUALS_DIR` (default `data/manuals/`), `ATM_TOP_K` (default 8), `ATM_SEARCH` (`hybrid` or `vector`, default `hybrid`), `ATM_AUTO_MACHINE` (default on; `0` turns off machine detection), `ATM_CHUNK_CHARS`, `ATM_CHUNK_OVERLAP`.

The first index build downloads Chroma's default embedding model (all-MiniLM-L6-v2, about 80 MB), which then runs locally.

## Tech

Python, pypdf, Chroma, sentence-embedding model (all-MiniLM-L6-v2), BM25 keyword search (built in), Anthropic Claude API, Streamlit, pytest.

## License

MIT for the code. Manuals belong to their publishers. The sample CP-200 manual in `samples/` is fictional and written for testing.
