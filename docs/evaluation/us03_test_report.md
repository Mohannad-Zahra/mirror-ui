# US-03 Test & Verification Report (Stages 3–7)

This report documents the automated unit/integration tests, 200-sample RICO calibrations, and live remote `Qwen2-VL-7B` (`GanymedeNil/Qwen2-VL-7B`) runs for **US-03 (#56)**.

---

## 1. Automated Test Suite Summary

| Suite / Command | Result | Notes |
|---|---|---|
| `python -m pytest -q` (full suite) | **346 passed, 10 skipped** (9.70s) | Baseline on `main` was `294 passed, 9 skipped` |
| `MIRROR_UI_REMOTE_E2E=1 python -m pytest -m remote -s tests/test_e2e_remote.py` | **1 passed** (25.20s) | Live call to `GanymedeNil/Qwen2-VL-7B`; `paddleocr` absent locally (graceful fallback) |

---

## 2. RICO Calibration Results (200 Screens)

Dataset: Hugging Face `creative-graphic-design/Rico` (`ui-screenshots-and-hierarchies-with-semantic-annotations/test-00000-of-00001.parquet`), scaled to `MAX_IMAGE_DIMENSION = 1280`.

- **Stage 4 Containment (`ISSUE-016`):** Grid search `[0.70, 0.75, 0.80, 0.85, 0.90]` → **`CONTAINMENT_THRESHOLD = 0.75`** (`Mean TED = 1.9350`, `Mean Norm TED = 0.2656`). See [calibration_results.md](calibration_results.md).
- **Stage 5 Gap Cut-offs (`ISSUE-019`):** Jenks natural breaks (`k = 4`) across 208 containers → **`GAP_THRESHOLDS_PX = (11, 37, 91)`**.

---

## 3. Test 1 — `cards_page.png` (Stubbed VLM + OCR — Expected UIR)

Source generator: [`tests/fixtures/make_cards_fixture.py`](../../tests/fixtures/make_cards_fixture.py) (`1600×1000`, `resize_ratio = 0.8`).

| Input Image | Expected Debug Overlay (`1600×1000`) |
|---|---|
| ![cards_page.png](assets/us03/cards_page.png) | ![cards_page_expected_overlay.png](assets/us03/cards_page_expected_overlay.png) |

### Expected UIR Output ([`cards_page_expected_ui_tree.json`](assets/us03/cards_page_expected_ui_tree.json))

- `root` (`container`, `1600×1000`, `direction: "column"`, `gap: "small"`)
  - `navbar_0` (`navbar`, `text: "MirrorUI"`)
  - `text_0` (`text_block`, `text: "Featured Plans"` — promoted from orphan OCR region)
  - `cards_row` (`section`, `direction: "row"`, `gap: "medium"`)
    - `card_0`, `card_1`, `card_2` (`container` → `[image, text_block, text_block, button]`)
    - Each flagged with:
      ```json
      "repeated_pattern": {
        "is_repeated": true,
        "instance_count": 3,
        "suggested_component_name": "Card",
        "variable_props": ["children[1].text", "children[2].text", "children[3].text"]
      }
      ```

### Live Remote Run on `cards_page.png` (`GanymedeNil/Qwen2-VL-7B`)

- **Stage 2A:** `status = success`, **6 elements** detected (`3` `card`s + `3` `button`s).
- **Stage 2B:** `status = failed` (`ModuleNotFoundError: No module named 'paddleocr'` in local Python 3.13 env).
- **Stage 7:** `root` (`container`, `1600×1000`, `direction: "grid"`, `gap: "small"`) containing `elem_0..elem_5`, back-scaled to `1600×1000`, passing `ingest_ui_tree()`.

---

## 4. Test 2 — `login_page.png` (Live Remote Qwen2-VL-7B vs. Expected UIR)

| Input Image (`1600×1000`) | Live Remote Debug Overlay (`1600×1000`) |
|---|---|
| ![login_page.png](assets/us03/login_page.png) | ![login_page_debug_overlay.png](assets/us03/login_page_debug_overlay.png) |

### Actual Live Output ([`login_page_remote_ui_tree.json`](assets/us03/login_page_remote_ui_tree.json))

- **Stage 2A (`GanymedeNil/Qwen2-VL-7B`):** Detected **6 elements** (`1` `card`, `2` `input`s, `3` `button`s).
- **Stage 2B:** `paddleocr` not installed locally (`text: null` on all nodes).
- **Stage 4–7:** All 5 controls nested inside `elem_0` (`card`) as the single natural root (`parent_id: null`), `direction: "column"`, `gap: "medium"`, `align: "start"`, `justify: "end"`, back-scaled to `1600×1000`, passing `ingest_ui_tree()`.

```json
{
  "schema_version": "1.0.0",
  "modality": "screenshot",
  "image_dimensions": { "width": 1600, "height": 1000 },
  "root": {
    "id": "elem_0",
    "type": "card",
    "bounds": { "x": 425.0, "y": 225.0, "w": 750.0, "h": 775.0 },
    "text": null,
    "direction": "column",
    "gap": "medium",
    "align": "start",
    "justify": "end",
    "parent_id": null,
    "children": [
      { "id": "elem_1", "type": "input",  "bounds": { "x": 456.25, "y": 400.0,  "w": 718.75, "h": 50.0 } },
      { "id": "elem_2", "type": "input",  "bounds": { "x": 456.25, "y": 543.75, "w": 718.75, "h": 50.0 } },
      { "id": "elem_3", "type": "button", "bounds": { "x": 456.25, "y": 712.5,  "w": 718.75, "h": 50.0 } },
      { "id": "elem_4", "type": "button", "bounds": { "x": 456.25, "y": 862.5,  "w": 718.75, "h": 50.0 } },
      { "id": "elem_5", "type": "button", "bounds": { "x": 456.25, "y": 912.5,  "w": 718.75, "h": 50.0 } }
    ]
  }
}
```

### Expected Login-Page UIR Structure (Reference: [`docs/schemas/examples/login_form/ui_tree.json`](../schemas/examples/login_form/ui_tree.json))

With fine-tuned Stage 2A + local PaddleOCR enabled, the full expected hierarchy additionally captures:
- Top `header` / `navbar` (`MirrorUI` + `Sign up` link)
- Centered `card` → `form` containing:
  - Heading + subtitle `text_block`s
  - Labeled `input`s (`"Email"`, `"Password"`)
  - Options `container` (`direction: "row"`): `checkbox` (`"Remember me"`) + `link` (`"Forgot password?"`)
  - Primary `button` (`"Sign In"`)
  - `divider`
  - OAuth `container` (`direction: "row"`) with 2 repeated `button`s (`"Google"`, `"GitHub"`)
