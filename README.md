# DocuMind

**Document AI for invoices, receipts and utility bills**

Upload a photo, a scan or a PDF. DocuMind reads the vendor, NTN, document number, dates, line items, sales tax and total, checks that the numbers add up, and puts the bill in the payables queue.

![DocuMind home page](./assets/documind-home.png)

## Results

| Measure | Result |
| --- | --- |
| Fields exactly right on 600 unseen Pakistani-style documents | 96.8% |
| Company, address, date and total exactly right on real receipts (SROIE test set, never trained on) | 77.2% |

The Pakistani training and test documents are synthetic, so real vendor layouts will score lower until the model has seen a few hundred real documents. English print only, no Urdu and no handwriting.

## What it does

- **Reads documents:** deep learning OCR (docTR) plus a layout model trained for this project. Every field is highlighted on the page where it was found.
- **Checks the numbers:** line items add up, subtotal plus tax equals the total, the tax rate is real, NTN and dates are valid. Duplicates and tampered totals are flagged before payment.
- **Utility bills:** recognises PTCL, K-Electric, LESCO and SNGPL bills.
- **Payables, vendor statements and a sales tax register**, with CSV export and print.
- **Ask:** questions about the books in English, Urdu or Roman Urdu. Totals are calculated from the documents first, so every figure it quotes is real.

![Bills to pay](./assets/documind-payables.png)

| Read a document | Insights |
| --- | --- |
| ![Read a document](./assets/documind-extract.png) | ![Insights](./assets/documind-insights.png) |

| Vendor statements | Sales tax register |
| --- | --- |
| ![Vendors](./assets/documind-vendors.png) | ![Sales tax register](./assets/documind-tax.png) |

## Architecture

```mermaid
flowchart LR
  IN[Photo / scan / PDF] --> PRE[Page clean-up<br/>flatten · deskew]
  PRE --> OCR[docTR OCR<br/>GPU]
  OCR --> LAY[Layout model]
  LAY --> KV[Field rules<br/>totals · tax · dates · bill types]
  KV --> CHK[Checks<br/>maths · duplicates · flags]
  CHK --> DB[(Document store)]
  DB --> AP[Payables · vendors · sales tax]
  DB --> ASK[Ask assistant]
  AP --> UI[Web app]
  ASK --> UI
```

## Tech stack

Python · PyTorch · docTR · FastAPI · PostgreSQL · React

The demo company (Ravi Textiles) and its vendors are fictional.

## What's in this repository

The core of the system: the synthetic data generator, page clean-up and OCR, the field extraction model, training and evaluation, and the extraction pipeline.

| File | What it does |
| --- | --- |
| `backend/synth.py` | Renders synthetic Pakistani invoices, thermal receipts and utility bills with word-level ground truth |
| `backend/augment.py` | Makes clean renders look like scans, phone photos and faded thermal paper, keeping the word boxes aligned |
| `backend/ocr.py` | Finds the page in a photo, flattens and straightens it, then runs OCR (docTR on the GPU, or Tesseract) |
| `backend/dataset.py` | Builds the training and test sets from ground-truth words, OCR'd augmented pages and SROIE receipts |
| `backend/model.py` | The field extractor: a small LayoutLM-style transformer trained from scratch (13.4M parameters) |
| `backend/extract.py` | Turns tagged words into a clean record and checks the maths: totals, GST rate, NTN, dates |
| `backend/keyvals.py` | Reads printed "Label: value" pairs as a second opinion on layouts the model has never seen |
| `backend/train.py` | Trains on the GPU and scores on 600 unseen synthetic documents and 361 real SROIE receipts |
| `backend/eval*.py` | Held-out scoring: end to end from images, per document type, and which fields the label reader may override |
| `backend/pipeline.py` | The production path: file, clean page, OCR, model, checked record; about a second per page on one CPU thread |
| `models/metrics.json` | The scores in the results table, as written by `train.py` |

Not in this repo: the web API, the payables and tax register, the React app, the trained weights and the datasets. If you're hiring and want to see the rest, email me (the address is on my profile) and I'll walk you through the whole system on a call.

The code is here to read and review, not to reuse. See [LICENSE](LICENSE).

© 2026 Wasil Nadeem. All rights reserved.
