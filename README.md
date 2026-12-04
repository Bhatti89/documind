# DocuMind

**Document AI for invoices, receipts and utility bills**

Upload a photo, a scan or a PDF. DocuMind reads the vendor, NTN, document number, dates, line items, sales tax and total, checks that the numbers add up, and puts the bill in the payables queue.

**Live:** https://documind.twinstackstudio.com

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

## Source code

The source code is private. This repository shows what the system does and how well it works. I'm happy to walk through the code and design in an interview.

© 2026 Wasil Nadeem. All rights reserved.
