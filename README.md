# Manga Translator (local)

Translate Chinese, Japanese and Korean manga, manhua and manhwa pages into English **entirely on your own machine**. Text is detected with RapidOCR, translated by a local Qwen model running in Ollama, and typeset back into the original speech bubbles.

- No cloud services, API keys, accounts or uploads
- Runs on CPU with about 8 GB of RAM
- Streamlit web app **and** command-line tool
- Handles single pages, whole chapter folders and long webtoon strips

<!-- Add a before/after screenshot here, e.g. docs/before-after.png -->

---

## Quick start

```bash
# 1. Local translation model
ollama pull qwen3.5:4b

# 2. Python dependencies (Python 3.10+)
pip install -r requirements.txt

# 3a. Web app
streamlit run app.py

# 3b. ...or command line
python manga_translator.py page.jpg
python manga_translator.py chapter_folder/ -o translated/ --model qwen3.5:4b --ltr --debug
```

Keep `animeace2_reg.ttf` next to the scripts. The OCR models ship inside the `rapidocr` wheel, so there is no extra download for Chinese or Japanese.

| CLI flag | Meaning |
|---|---|
| `--src zh\|ja\|ko` | Source language (default `zh`) |
| `--ltr` | Left-to-right reading order (most manhua and manhwa) |
| `--raw skip` | Leave text that is not in a bubble (sound effects, narration) untouched |
| `--ocr-size medium` | Larger, more accurate OCR model (downloads on first use) |
| `--glossary names.txt` | Fixed translations, one `source = English` per line |
| `--debug` | Also save an image showing what was detected |

---

## System architecture

Everything runs on one machine. The only network traffic is `localhost` calls to Ollama.

```mermaid
flowchart LR
    U([Reader]) --> UI["Streamlit app<br/>app.py"]
    U -.-> CLI["CLI<br/>manga_translator.py"]

    subgraph Local["Your machine (no outbound traffic)"]
        UI --> PIPE
        CLI --> PIPE

        subgraph PIPE["Pipeline: manga_translator.py"]
            direction TB
            OCR["1. OCR<br/>RapidOCR + ONNX Runtime (CPU)"]
            BUB["2. Bubble finder<br/>OpenCV flood-fill"]
            TR["3. Translator client<br/>one request per page"]
            CLN["4. Cleaner<br/>flat fill / inpaint"]
            TYP["5. Typesetter<br/>Pillow + integral-image fit"]
            OCR --> BUB --> TR --> CLN --> TYP
        end

        TR <-->|"HTTP /api/chat<br/>JSON-schema output"| OLL["Ollama server<br/>qwen3.5:4b"]
        CLN -.->|optional| LAMA["LaMa inpainting<br/>lama_fp32.onnx"]
        TYP --- FONT[("animeace2_reg.ttf")]
        TR --- GLOS[("glossary.txt<br/>optional")]
    end

    TYP --> OUT[/"Translated page<br/>.png"/]
```

### What happens to one page

```mermaid
sequenceDiagram
    autonumber
    actor R as Reader
    participant A as app.py
    participant P as Pipeline
    participant O as RapidOCR
    participant L as Ollama (Qwen)

    R->>A: Upload pages, press Translate
    loop each page, in natural filename order
        A->>P: translate_image()
        P->>P: plan_slices(): cut long strips at quiet rows
        loop each slice
            P->>O: detect_text() (single pass, angle classifier off)
            O-->>P: text lines + confidence
            P->>P: build_blocks(): bubbles and raw text
            P->>L: all blocks on the slice as one JSON request
            L-->>P: {"translations":[{"id","text"}]}
            P->>P: clean_bubble() / inpaint_raw()
            P->>P: plan_bubble_group(): fit text to the bubble outline
        end
        P-->>A: translated image + log
    end
    A-->>R: Before/after slider, text table, downloads
```

### How a speech bubble is found

Bubbles are located by their **outline**, not guessed from how far apart the text is.

```mermaid
flowchart TD
    A["OCR line boxes"] --> B["Threshold the page<br/>white ≥ 190 / black ≤ 70"]
    B --> C["Paint the OCR boxes into the mask<br/>so the text does not punch holes"]
    C --> D["Opening removes 1-2 px bridges<br/>(gaps in the outline)"]
    D --> E["Connected components"]
    E --> F{"Region larger than<br/>22% of the page?"}
    F -- yes --> G["restrict_to_text():<br/>keep only the flat area around the text"]
    F -- no --> H
    G --> I{"Flat enough?"}
    I -- no --> RAW
    I -- yes --> H["Cut necks with a disc sized to the text<br/>(separates bubble from white artwork)"]
    H --> J{"Convex-hull fill ≥ 0.45?"}
    J -- no --> RAW["Raw text on the artwork"]
    J -- yes --> K["Cluster lines by gap<br/>(touching balloons are split)"]
    K --> BUB["Block(kind = bubble, shape = mask)"]
    RAW --> R2["Block(kind = raw)"]
```

### In-memory data model

There is no database. A page is processed as a short-lived set of objects and then discarded.

```mermaid
classDiagram
    class Line {
        x1 y1 x2 y2
        text
        conf
        polarity
        vertical()
        thickness()
    }
    class Block {
        lines: list~Line~
        kind: bubble | raw
        polarity
        shape: mask
        shape_origin
        text
        translation
        bbox()
    }
    class OllamaTranslator {
        model
        host
        glossary
        history: deque(8)
        translate(texts)
    }
    class Context {
        ocr
        translator
        font_path
        src
        raw
        rtl
        model_dir
    }
    Block "1" o-- "1..*" Line
    Context --> OllamaTranslator
    Context ..> Block : process_slice()
```

### Typesetting

```mermaid
flowchart LR
    A["Translated text"] --> B["Candidate font sizes<br/>large to small"]
    B --> C["Wrap variants<br/>greedy, balanced, hyphenated"]
    C --> D["Check every line rectangle<br/>against free bubble area<br/>(integral image, all positions at once)"]
    D --> E{"Fits?"}
    E -- no --> B
    E -- yes --> F["Pick position nearest<br/>bubble centre / original text"]
    F --> G["Page-wide cap:<br/>no balloon above 1.25 × median size"]
    G --> H["Draw"]
```

---

## Design decisions: the "why"

### Why fully local, with no database and no cloud

This project deliberately has **no database and no cloud deployment**, so there is no schema or hosting budget to justify. The constraints it was designed around instead:

| Constraint | Decision |
|---|---|
| **Cloud budget: $0** | No hosted LLM, OCR or storage. Per-page translation cost is electricity. |
| **Privacy** | Pages never leave the machine. Nothing is logged remotely or used for training. |
| **No rate limits or outages** | Batch a whole chapter overnight; works offline. |
| **Hardware: 8 GB RAM, CPU only** | Every model choice below is sized to fit next to the others. |
| **No persistent state** | A translation is a pure function of image + settings + glossary, so there is nothing to migrate, back up or secure. Output images are the only artefact. |

> If you later add a library of chapters, translation memory or a job queue, SQLite would be the natural first step: single file, no server, same local-first story.

### Model and tooling choices

| Choice | Why |
|---|---|
| **Qwen 3.5 4B via Ollama** | Strong Chinese and Japanese for its size and it fits in 8 GB with the OCR models. Ollama gives one HTTP API for any model, so swapping is `--model`. |
| **`num_ctx = 4096`** | The KV cache grows with context. A page of dialogue plus glossary and recent history is small, so a small context saves RAM. |
| **`keep_alive = 10m`, `think = false`** | Keeps the model loaded between pages, and skips reasoning tokens that would cost seconds per page for no gain on short dialogue. |
| **RapidOCR (PP-OCR, ONNX, CPU)** | The "small" models ship inside the wheel (about 30 MB), need no GPU and no PyTorch. ONNX Runtime keeps install size and memory low. |
| **OpenCV + NumPy for layout** | Bubble detection and cleaning are classical image operations: deterministic, fast and debuggable with `--debug`. No extra model. |
| **Pillow + a manga font** | Pillow gives precise glyph metrics for fitting. AnimeAce matches the lettering readers expect. |
| **Streamlit** | Turns the pipeline into a UI without a separate frontend or API layer. Uses system fonts only, so the page works offline too. |

### Pipeline decisions

| Decision | Reasoning |
|---|---|
| **Single OCR pass** | An earlier version ran OCR at two scales. That doubled the time and produced duplicate "ghost" detections. One pass, angle classifier off (manga text is never upside down). |
| **Confidence floor (0.50) and script filter** | Low-confidence lines are almost always artwork or noise. Each line must contain at least one character of the source script. |
| **Find bubbles by flood-fill** | Distance-based grouping merges neighbouring balloons and misses irregular ones. The white region enclosed by the outline *is* the bubble. |
| **Neck cutting** | Bubbles often touch white artwork (coats, sky). Opening with a disc sized to the text severs those thin connections but keeps the round body. |
| **One request per page** | Gives the model the whole scene and amortises prompt overhead: far fewer round-trips than one request per balloon, and better pronoun and tone choices. |
| **Structured JSON output** | A JSON schema on the request makes results parseable. If the batch fails or the model skips an id, only the missing balloons are retried individually. |
| **Rolling history and glossary** | The last 8 translated lines carry continuity between pages. A glossary pins names and terms so they stay consistent across a chapter. |
| **Flat fill inside bubbles, inpainting outside** | A bubble interior is a flat colour, so filling it is perfect and cheap. Text on artwork needs real inpainting: LaMa (ONNX) if the model file is present, otherwise OpenCV Telea. |
| **Fit by integral image** | A previous approach could leave text partly outside the bubble. Now every candidate line is tested against the actual free area of the bubble at all positions at once, so nothing can overflow. |
| **Page-wide font cap** | A short balloon may not use a font much bigger than the typical one on the page (cap = 1.25 × median), which keeps the page looking consistent. |
| **Slice long strips** | Webtoon strips are cut at the quietest rows (lowest row standard deviation) so OCR and flood-fill see page-sized images and never cut a bubble in half. |
| **Read and write images through NumPy** | `cv2.imread` fails on non-ASCII paths on Windows. |

---

## Resource budget and bottlenecks

| Budget | Limit | How the design stays inside it |
|---|---|---|
| Cloud spend | $0 | Everything local |
| RAM | about 8 GB total | 4B model, 4096 context, small OCR models, one slice in memory at a time, `gc.collect()` between pages |
| Compute | CPU only | ONNX Runtime for OCR, classical CV for layout, LaMa optional |
| Network | localhost only | Ollama on `127.0.0.1:11434` |

| Bottleneck | Mitigation |
|---|---|
| **LLM generation is the slowest step** | One request per page, short prompts, capped output (`num_predict = 1500`), small context, model kept warm |
| **Duplicate OCR work** | Single-scale pass, classifier disabled |
| **Neural inpainting is expensive** | Used only for text on artwork. Bubbles use a flat fill. Falls back to OpenCV if LaMa is missing or its output looks wrong |
| **Memory on tall strips** | Sliced into page-sized pieces, stitched at the end |
| **Cold start** | OCR models are cached for the whole Streamlit session (`st.cache_resource`) |
| **Model returns bad JSON** | Tolerant parser, then per-balloon retry |

Measure on your own hardware: the CLI prints seconds per page, and the app shows total time. Add your numbers here once you have them.

---

## Configuration

Constants at the top of `manga_translator.py`:

| Name | Default | Effect |
|---|---|---|
| `DEFAULT_MODEL` | `qwen3.5:4b` | Ollama model |
| `OLLAMA_NUM_CTX` | `4096` | Context window (RAM vs. history) |
| `MIN_OCR_CONF` | `0.50` | Drop OCR lines below this |
| `LIGHT_T` / `DARK_T` | `190` / `70` | Gray levels counted as white or black bubble |
| `MAX_BUBBLE_FRACTION` | `0.22` | Larger regions are treated as background |
| `BUBBLE_GAP` | `0.55` | Lines closer than this (× text size) share a balloon |
| `NECK_CUT` | `0.5` | Bubble necks narrower than this (× text size) are cut |
| `MIN_FONT` | `10` | Smallest typeset size |
| `LAMA_MODEL` | `lama_fp32.onnx` | Optional neural inpainting model, used only if the file exists |

Glossary file format:

```text
# comments are ignored
贵水 = Kisui
```

---

## Project layout

```text
.
├── app.py                  # Streamlit web app
├── manga_translator.py     # OCR, bubble detection, translation, cleaning, typesetting, CLI
├── animeace2_reg.ttf       # Lettering font
├── requirements.txt
├── .streamlit/config.toml  # Theme
└── lama_fp32.onnx          # optional
```

## Known limitations

- Reading order is a heuristic (horizontal bands, then right-to-left or left-to-right). Unusual layouts can reorder balloons.
- Quality depends on the model. A 4B model is fast but will occasionally mistranslate idioms. Use a larger model with `--model` if you have the RAM.
- Korean uses PP-OCRv5 models, which download on first use.
- Heavily stylised or hand-lettered sound effects may not be detected.

## Credits

[RapidOCR](https://github.com/RapidAI/RapidOCR), [ONNX Runtime](https://onnxruntime.ai/), [OpenCV](https://opencv.org/), [Pillow](https://python-pillow.org/), [Ollama](https://ollama.com/), [Qwen](https://github.com/QwenLM), [Streamlit](https://streamlit.io/), [LaMa](https://github.com/advimman/lama). Check the license of `animeace2_reg.ttf` before redistributing it.