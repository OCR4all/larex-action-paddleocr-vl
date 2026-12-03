# LAREX Action: PaddleOCR-VL

Layout analysis and text recognition for [LAREX](https://github.com/OCR4all/LAREX) with [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) through [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 3.8.0. Built from the [LAREX Action starter template](https://github.com/OCR4all/larex-action-starter).

## What it does

| Target | Mode | Result |
| --- | --- | --- |
| `PAGE` | `layout` (default) | Replaces the page with detected regions, their text lines and text, and a reading order. |
| `PAGE` | `regions` | Like `layout`, but without text, for use with another OCR Action. |
| `PAGE` | `lines` | Recognizes every existing text line and keeps all geometry. |
| `REGION` | any | Recognizes the text lines inside the selected regions. |
| `TEXT_LINE` | any | Recognizes the selected text lines. |

Layout mode runs three models:

1. PaddleOCR-VL's layout model (PP-DocLayoutV3 for 1.6, PP-DocLayoutV4 for 1.8) finds the regions and their reading order.
2. A PP-OCR text detection model finds the text lines inside each text region. Each line gets a baseline along the bottom edge of its box. A text region without detected lines gets one line covering the region.
3. The PaddleOCR-VL recognition model reads every line. The `native` backend reads one line after another; a vLLM server reads all lines of a page at once.

Recognized text is written to the `TextEquiv` with the index set by `textIndex`. It replaces only the text at that index: text at other indices, such as ground truth at index 0, is kept, and words and glyphs lose only their text at that index. The text of the enclosing region at that index is rebuilt from its lines. Each line may generate at most 256 tokens, which stops runaway repetitions early.

Tables get their structure from two more models, loaded only for pages with a table:

1. PP-LCNet tells ruled from unruled tables.
2. The matching RT-DETR table cell detector finds the cells.

Rows, columns and spans follow from the cell edges, and positions no cell covers get empty cells. Each cell becomes a `TextRegion` with a `TableCellRole`, and the table gets a `Grid`, `rows` and `columns`, so the LAREX table editor works on it directly. Text lines are detected in every cell and recognized like any other line; cells without detected lines stay empty. In the reading order, the table's cells follow row by row.

Regions are mapped from the PaddleOCR layout labels:

| PaddleOCR label | PAGE region |
| --- | --- |
| `text`, `content`, `abstract`, `reference`, `reference_content` | `TextRegion` `paragraph` |
| `doc_title`, `paragraph_title` | `TextRegion` `heading` |
| `figure_title` | `TextRegion` `caption` |
| `footnote`, `vision_footnote` | `TextRegion` `footnote` |
| `header`, `footer` | `TextRegion` `header`, `footer` |
| `number` | `TextRegion` `page-number` |
| `aside_text` | `TextRegion` `marginalia` |
| `image`, `header_image`, `footer_image` | `ImageRegion` |
| `table` | `TableRegion` with cells, grid, text lines and text |
| `chart` | `ChartRegion` |
| `display_formula`, `inline_formula` | `MathsRegion`, without text |
| `seal` | `GraphicRegion` `stamp` |
| anything else | `TextRegion` `other` |

Each region keeps its PaddleOCR label in the `custom` attribute, e.g. `structure {type:reference_content;}`. Headers, footers, footnotes, marginalia, images and charts are left out of the reading order, as PaddleOCR orders them.

## Setup

1. Copy `template.env` to `.env`, then set the dispatch secret and the origin of the LAREX server.

   ```bash
   cp template.env .env
   ```

2. Download the models of `PADDLEOCR_VL_VERSION` into `MODEL_DIR`. PaddleOCR fetches them from Hugging Face.

   ```bash
   mkdir -p models
   MODEL_UID=$(id -u) MODEL_GID=$(id -g) docker compose --profile setup run --rm --build models
   ```

   Without this step the first run downloads them, which can exceed `ACTION_LOADING_TIMEOUT`.

3. Start the processor.

   ```bash
   docker compose up -d --build
   ```

   For NVIDIA GPUs, add the overlay. It needs an x86_64 host with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and its CDI configuration, and installs `paddlepaddle-gpu` built for CUDA 12.6.

   ```bash
   docker compose -f compose.yml -f compose.gpu.yml up -d --build
   ```

   For faster recognition, run the recognition model on a vLLM server as well. The `compose.vllm.yml` overlay adds one, serves the downloaded PaddleOCR-VL 1.6 model and points the Action at it.

   ```bash
   docker compose -f compose.yml -f compose.gpu.yml -f compose.vllm.yml up -d --build
   ```

4. Adjust the URLs and `secretRef` in `action.yml` and add the definition in LAREX. The endpoint path has to start with one of `LAREX_ROUTE_PREFIXES`.

## Configuration

The variables of the starter template are described in its [README](https://github.com/OCR4all/larex-action-starter#environment). This Action adds:

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` | required | Host directory mounted at `/models`, where PaddleOCR keeps its models. |
| `PADDLEOCR_VL_VERSION` | `v1.6` | `v1.6` or `v1.8`. Version 1.8 uses PP-DocLayoutV4 and was released on 2026-12-03. |
| `PADDLEOCR_DEVICE` | empty | Paddle device such as `cpu` or `gpu:0`. Empty uses the GPU when one is available. |
| `PADDLEOCR_VL_BACKEND` | `native` | Where the recognition model runs: `native` in this process, or a server such as `vllm-server`. |
| `PADDLEOCR_VL_SERVER_URL` | empty | URL of the recognition server for a server backend, e.g. `http://vllm:8080/v1`. |
| `PADDLEOCR_LINE_DETECTION_MODEL` | `PP-OCRv6_medium_det` | PP-OCR text detection model for the lines in layout mode, e.g. `PP-OCRv5_server_det`. |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.08` | Share of GPU memory the vLLM server of `compose.vllm.yml` reserves. |

`ACTION_LOADING_TIMEOUT` defaults to 600 seconds here, since loading the models takes longer than the template's 90 seconds.

With a server backend, the layout and line detection models still run in this container and only the recognition model runs on the server. The models of this container load for every run and free the GPU afterwards. The vLLM server keeps the recognition model loaded while it runs.

The vLLM server of `compose.vllm.yml` reserves the share of GPU memory given by `VLLM_GPU_MEMORY_UTILIZATION`, `0.08` by default. On a 48 GB GPU that is about 4.7 GB, enough for a page of 80 lines at once. It serves the PaddleOCR-VL 1.6 model; for `v1.8`, change the model folder and `--served-model-name` in the overlay. Other servers are described in the [PaddleOCR-VL usage guide](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html).

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `mode` | `layout` | `layout`, `regions` or `lines`, for `PAGE` runs. |
| `layoutThreshold` | `0.3` | Minimum confidence of detected regions in layout mode. |
| `textIndex` | `1` | `TextEquiv` index the recognized text is written to. `-1` writes text without an index. |

## Pinned versions

- `paddleocr` 3.8.0 and `paddlepaddle` 3.3.1. The GPU image installs `paddlepaddle-gpu` built for CUDA 12.6 from Paddle's package index, and Linux arm64 gets the CPU build from there too, since PyPI has no wheel for it.
- vLLM 0.19.0 in `compose.vllm.yml`, the version PaddleOCR 3.8.0 installs for its own vLLM server.

## Licences

The Action is MIT licensed. PaddleOCR, vLLM and the PaddleOCR-VL 1.6 weights are published under Apache 2.0. Check the model card of a newer version before switching to it.

## Development

```bash
uv sync --extra cpu --extra test
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests use a fake pipeline and do not load the models.
