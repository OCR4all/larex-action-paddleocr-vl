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

The layout model's region scores and the line detector's line scores go into `Coords/@conf`. A line that only covers a region without detected lines has none.

Recognized text is written to the `TextEquiv` with the index set by `textIndex`. It replaces only the text at that index: text at other indices, such as ground truth at index 0, is kept, and words and glyphs lose only their text at that index. A PP-OCRv6 recognizer's line score goes into the line's `TextEquiv/@conf`; PaddleOCR-VL gives no score, so its lines and all region texts have none. The text of the enclosing region at that index is rebuilt from its lines. Each line may generate at most 256 tokens, which stops runaway repetitions early.

Tables get their structure from two more models, loaded only for pages with a table:

1. PP-LCNet tells ruled from unruled tables.
2. The matching RT-DETR table cell detector finds the cells.

Rows, columns and spans follow from the cell edges, and positions no cell covers get empty cells. Each cell becomes a `TextRegion` with a `TableCellRole`, and the table gets a `Grid`, `rows` and `columns`, so the LAREX table editor works on it directly. Text lines are detected in every cell and recognized like any other line; cells without detected lines stay empty. A cell's `Coords/@conf` is the score of its detected cell; cells filling uncovered positions have none. In the reading order, the table's cells follow row by row.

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

## Recognition models

`recognitionModel` chooses what reads the text lines:

- PaddleOCR-VL, the default.
- The official PP-OCRv6 recognizers `PP-OCRv6_tiny_rec`, `PP-OCRv6_small_rec` and `PP-OCRv6_medium_rec`.
- Every model folder in `MODEL_DIR/custom`, such as models trained with the training Action below.

PP-OCRv6 models run in the worker, need no vLLM server, and read a page's lines in batches of `PADDLEOCR_RECOGNITION_BATCH_SIZE`. In layout mode the regions and lines still come from PaddleOCR-VL's layout model and the line detector; only the recognition changes.

A custom model is a folder named like the model, made of letters, digits, dots, hyphens and underscores. It holds a PaddleOCR inference model, `inference.json`, `inference.pdiparams` and `inference.yml`, either directly or in an `inference` subfolder. `Global.model_name` in `inference.yml` names the architecture, e.g. `PP-OCRv6_small_rec`. For example, to add the Armenian model of [hye-paddle](https://github.com/calfa-co/hye-paddle):

```bash
cp -r hye-paddle/small "$MODEL_DIR/custom/hye-small"
```

The model appears in the list the next time the run dialog loads it. To remove a model, delete its folder. Check a model's licence before adding it; hye-paddle's models are CC BY-NC 4.0.

## Training

`training.yml` defines a second Action, PaddleOCR-VL Training, served by the same container under `/training`. It fine-tunes a PP-OCRv6 recognizer on the text lines of a LAREX dataset and publishes it to `MODEL_DIR/custom/<modelName>`, where the recognition model list picks it up.

1. Every text line with text at `textIndex` (default `0`, ground truth) is cut out exactly as the Action cuts lines for recognition.
2. Items in the `VAL` split measure accuracy after every epoch. Without them, a fixed tenth of the training lines is held out.
3. Characters missing from the base model's dictionary are added. The base model's weights for its known characters are kept, so the new model starts from what the base model reads.
4. PaddleOCR trains for `epochs` passes with a cosine learning rate peaking at `learningRate`, and keeps the epoch with the best validation accuracy. Training uses the full line width, and keeps the base model's BatchNorm statistics, since a few dozen pages give small batches.
5. The best epoch is exported, read through the same inference path as the recognition Action, and scored on the validation lines. The model folder appears only once all of this succeeded.

`baseModel` can be an official PP-OCRv6 model or a model trained before, which continues from its weights and dictionary. Models added by hand, such as hye-paddle, have no training weights and cannot be fine-tuned.

A model folder from training holds:

| Path | Content |
| --- | --- |
| `inference.json`, `inference.pdiparams`, `inference.yml` | The exported model the recognition Action loads. |
| `train/best_accuracy.pdparams`, `train/config.yml`, `train/dict.txt` | Weights, PaddleOCR config and dictionary to continue training from. |
| `metadata.json` | Base model, validation accuracy and character error rate, line counts and training settings. |

Training and recognition share the GPU: the container runs one run at a time, and waiting runs send heartbeats until it is their turn. Every model is visible to every user of the Action. Training needs the PaddleOCR 3.8.0 training code, which the image keeps in `/opt/PaddleOCR`, and downloads the base model's pretrained weights once into `MODEL_DIR/.training/pretrained`.

To register it, adjust the URLs in `training.yml` like those of `action.yml`, keeping `/training` after the route prefix, and add it in LAREX. Both definitions use the same `secretRef`. The training Action's processor ID is `TRAINING_PROCESSOR_ID`, by default `LAREX_PROCESSOR_ID` followed by `-training`, which must match the `id` in `training.yml`.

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

4. Adjust the URLs and `secretRef` in `action.yml` and add the definition in LAREX. The endpoint path has to start with one of `LAREX_ROUTE_PREFIXES`. For training, do the same with `training.yml`.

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
| `PADDLEOCR_RECOGNITION_BATCH_SIZE` | `16` | Text lines a PP-OCRv6 recognizer reads at once. |
| `PADDLEOCR_CUSTOM_MODEL_DIR` | `/models/custom` | Folder of the custom recognition models. |
| `TRAINING_PROCESSOR_ID` | `<LAREX_PROCESSOR_ID>-training` | Processor ID of the training Action. |
| `TRAINING_WORK_DIR` | `/models/.training` | Working folder of training runs and cache of pretrained weights. It must be on the same file system as `PADDLEOCR_CUSTOM_MODEL_DIR`. |
| `TRAINING_SOURCE_DIR` | `/opt/PaddleOCR` | PaddleOCR training code. |
| `TRAINING_TIMEOUT` | empty | Maximum seconds for training, export and evaluation each. Empty means no limit. |
| `TRAINING_BATCH_SIZE` | `16` | Text lines per training step. |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.08` | Share of GPU memory the vLLM server of `compose.vllm.yml` reserves. |

`ACTION_LOADING_TIMEOUT` defaults to 600 seconds here, since loading the models takes longer than the template's 90 seconds.

With a server backend, the layout and line detection models still run in this container and only the recognition model runs on the server. The models of this container load for every run and free the GPU afterwards. The vLLM server keeps the recognition model loaded while it runs.

The vLLM server of `compose.vllm.yml` reserves the share of GPU memory given by `VLLM_GPU_MEMORY_UTILIZATION`, `0.08` by default. On a 48 GB GPU that is about 4.7 GB, enough for a page of 80 lines at once. It serves the PaddleOCR-VL 1.6 model; for `v1.8`, change the model folder and `--served-model-name` in the overlay. Other servers are described in the [PaddleOCR-VL usage guide](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html).

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `mode` | `layout` | `layout`, `regions` or `lines`, for `PAGE` runs. |
| `layoutThreshold` | `0.3` | Minimum confidence of detected regions in layout mode. |
| `recognitionModel` | `paddleocr-vl` | Model that reads the text lines, see [Recognition models](#recognition-models). |
| `textIndex` | `1` | `TextEquiv` index the recognized text is written to. `-1` writes text without an index. |

The training Action takes:

| Parameter | Default | Description |
| --- | --- | --- |
| `modelName` | required | Name of the new model folder. It must not exist yet. |
| `baseModel` | `PP-OCRv6_small_rec` | Official PP-OCRv6 recognizer or trained model to start from. |
| `textIndex` | `0` | `TextEquiv` index of the ground truth. |
| `epochs` | `50` | Passes over the training lines. |
| `learningRate` | `0.0002` | Peak learning rate. |

## Pinned versions

- `paddleocr` 3.8.0 and `paddlepaddle` 3.3.1. The GPU image installs `paddlepaddle-gpu` built for CUDA 12.6 from Paddle's package index, and Linux arm64 gets the CPU build from there too, since PyPI has no wheel for it.
- vLLM 0.19.0 in `compose.vllm.yml`, the version PaddleOCR 3.8.0 installs for its own vLLM server.
- The PaddleOCR 3.8.0 training code from the `v3.8.0` tag, checked against its SHA-256 in the `Dockerfile`. Its PP-OCRv6 backbone pools training features to a fixed 40 steps, meant for word crops; the training Action pools them as inference does, to a width of one eighth of the line, so full lines fit.
- `opencv-python-headless`, which `albumentations` pulls in, is overridden away, since `paddlex` installs `opencv-contrib-python` and both provide `cv2`.

## Licences

The Action is MIT licensed. PaddleOCR, vLLM and the PaddleOCR-VL 1.6 weights are published under Apache 2.0. Check the model card of a newer version before switching to it.

## Development

```bash
uv sync --extra cpu --extra train --extra test
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests use a fake pipeline and do not load the models or train.
