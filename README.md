# paperless-gemini-ocr

A parser plugin for [Paperless-ngx](https://github.com/paperless-ngx/paperless-ngx) 3.x
that lets Google Gemini read your scans while they are being imported.

Status: early. Written for and tested with Paperless-ngx 3.4.2.

## What it does

- Scanned pages are sent to Gemini during consumption. The document appears in
  Paperless with the model's text already in place. There is no second
  service, no queue, no trigger tag and no later overwrite of the content.
- Pages are read in parallel, one request per page, with a time limit and
  retries.
- Pages with real embedded text (born-digital PDFs) keep that text and are
  never sent anywhere. The decision is made per page, so a contract with a
  scanned signature page gets both.
- A PDF page counts as a scan when an image covers most of it, even if the
  scanner added its own text layer. Whatever is doubtful (no text layer, a
  large image with only a caption, content the analysis cannot see into) goes
  to the model, because calling a scan "digital" would lose its content.
- If the model fails for a page, the import still succeeds: Tesseract reads
  exactly the failed pages, and the document is tagged `ocr-review` with a
  note naming them. Nothing is silently worse.
- "Reprocess" on an existing document uses the plugin too. There a model
  failure aborts the reprocessing, so good text is never replaced by fallback
  text: the document stays as it was and Paperless logs the error.
- A page the model reports as rotated is read a second time, turned the
  right way up, and that reading is the one kept. Upside-down text is read
  worse otherwise (Hebrew pages: 59 instead of 97 percent agreement with the
  upright reading; German pages showed no difference). Such pages are turned
  upright in the archive PDF. The original file is never modified.
- A page the model calls empty is not taken on its word. If the page has a
  text layer of its own, the page counts as failed and keeps that text.
  Otherwise Tesseract takes a quick look at a small rendering of the page
  (about a second per page): if it sees text, or could not
  look, the page counts as failed too, gets proper local OCR text, and the
  document is tagged. Scanner specks on a blank page are not taken for text.
  The look uses the OCR languages of the installation, so it cannot vouch
  for scripts Tesseract is not set up for. With `PAPERLESS_OCR_MODE=off`
  there is nothing to check against.
- A rate limit that says how long to wait (HTTP 429 with a retry delay) is
  waited out, up to two minutes and never past the document's time limit,
  instead of using up the attempts within seconds.
- Optionally, a second, stronger model reads the pages that need it:
  handwriting in the scripts you name, and pages the first model could not
  read at all. See [A second model for hard pages](#a-second-model-for-hard-pages).

Archive PDF, thumbnail, page count and metadata come from the built-in
Tesseract parser, which this plugin extends.

## Privacy

Scanned pages are uploaded to the Google Gemini API. Do not install this if
that is not acceptable for your documents. The plugin declares
`uses_remote_service`, so Paperless' own switch applies: with
`PAPERLESS_REMOTE_OCR_MODE=workflow_only`, only documents that a workflow
marks for remote OCR are sent; everything else is processed locally.

## Installation (Docker)

1. Download the wheel from the releases page into a folder next to your
   `docker-compose.yml`, for example `./gemini-ocr/`.
2. Put an install script into the same folder, `./gemini-ocr/install.sh`:

   ```bash
   #!/bin/bash
   set -e
   wheel=$(ls /opt/gemini-ocr/paperless_gemini_ocr-*.whl 2>/dev/null | sort -V | tail -n 1)
   if [ -z "$wheel" ]; then
       echo "gemini-ocr: no wheel in /opt/gemini-ocr, the plugin is NOT installed" >&2
       exit 1
   fi
   pip install --no-index --no-deps --force-reinstall "$wheel"
   ```

   The script must belong to root and must not be writable by others
   (`sudo chown root:root install.sh && sudo chmod 755 install.sh`).
   Paperless skips all custom init scripts otherwise and starts without the
   plugin. The plugin only needs libraries Paperless-ngx already ships, so
   nothing is downloaded when the container starts.
3. Mount both and set the API key. Paperless runs every file it finds in
   `/custom-cont-init.d`, so only the script goes there:

   ```yaml
   services:
     webserver:
       volumes:
         - ./gemini-ocr/install.sh:/custom-cont-init.d/install-gemini-ocr.sh:ro
         - ./gemini-ocr:/opt/gemini-ocr:ro
       environment:
         PAPERLESS_GEMINI_OCR_API_KEY: ${GEMINI_API_KEY}
   ```

4. Recreate the container and look for this line in the log:

   ```
   Loaded third-party parser 'Gemini OCR' v0.2.0 by pipamann (entrypoint: 'gemini_ocr').
   ```

   If the line is missing, the plugin is not installed and every document is
   read by Tesseract as before; the container log then says why
   (`[custom-init]` lines).

Without an API key the plugin stays inactive and Paperless behaves as before.
To remove it, delete the two mounts and recreate the container.

## Configuration

All variables are optional except the API key.

| Variable | Default | Meaning |
|---|---|---|
| `PAPERLESS_GEMINI_OCR_API_KEY` | – | Gemini API key. `..._API_KEY_FILE` reads it from a file. |
| `PAPERLESS_GEMINI_OCR_MODEL` | `gemini-3.8-flash` | Model id. |
| `PAPERLESS_GEMINI_OCR_THINKING` | `low` | `low`/`medium`/`high` (thinking level), a number (thinking budget) or `default`. |
| `PAPERLESS_GEMINI_OCR_MEDIA_RESOLUTION` | `high` | `low`, `medium`, `high` or `default`. |
| `PAPERLESS_GEMINI_OCR_PAGE_INPUT` | `pdf` | Send PDF pages as single-page PDFs (`pdf`) or rendered JPEGs (`image`). |
| `PAPERLESS_GEMINI_OCR_RENDER_DPI` | `200` | Resolution for rendered pages. |
| `PAPERLESS_GEMINI_OCR_CONCURRENCY` | `8` | Pages of one document read at the same time. |
| `PAPERLESS_GEMINI_OCR_REQUEST_TIMEOUT` | `90` | Seconds per request. |
| `PAPERLESS_GEMINI_OCR_MAX_ATTEMPTS` | `3` | Attempts per page. |
| `PAPERLESS_GEMINI_OCR_DOCUMENT_TIMEOUT` | `600` | Seconds for all pages of a document. |
| `PAPERLESS_GEMINI_OCR_DIGITAL_PAGES` | `embedded` | `embedded` keeps embedded text, `gemini` sends every page. |
| `PAPERLESS_GEMINI_OCR_SCAN_IMAGE_COVERAGE` | `0.7` | Share of a page covered by images from which it counts as a scan. |
| `PAPERLESS_GEMINI_OCR_LOCAL_OCR` | `fallback` | `fallback`: Tesseract only runs for pages the model failed on. `always`: Tesseract runs for every scan and the archive PDF keeps a text layer. |
| `PAPERLESS_GEMINI_OCR_ROTATE` | `upside-down` | `upside-down`: turn pages upright in the archive PDF that the model reports as rotated by 180°, and pages with any other rotation that the second reading confirmed. `all`: every reported rotation, confirmed or not (the model sometimes confuses 90° and 270°). `off`: never. |
| `PAPERLESS_GEMINI_OCR_REREAD_ROTATED` | `true` | Read a page reported as rotated again, turned upright; one to three more requests for such a page. |
| `PAPERLESS_GEMINI_OCR_ESCALATION_MODEL` | – | A second model that reads hard pages once more, for example `gemini-4-hydrogen`. Empty: off. See below. |
| `PAPERLESS_GEMINI_OCR_ESCALATION_SCRIPTS` | `any` | Scripts of handwriting that send a page to the second model, separated by commas, for example `hebrew` or `hebrew, arabic`. `any`: every handwritten page. |
| `PAPERLESS_GEMINI_OCR_ESCALATE_FAILED` | `true` | Give pages the first model could not read to the second model before Tesseract takes over, and have it read pages again that the first model marked as illegible as a whole. |
| `PAPERLESS_GEMINI_OCR_ESCALATION_THINKING` | – | Thinking setting for the second model, as for `THINKING`. Empty: the same as `THINKING`. `gemini-4-hydrogen` refuses numbers and `minimal` (HTTP 400); `low` is its lowest level. |
| `PAPERLESS_GEMINI_OCR_FAILURE_TAG` | `ocr-review` | Tag for documents with failed pages; empty disables it. |
| `PAPERLESS_GEMINI_OCR_FAILURE_NOTE` | `true` | Add a note naming the failed pages. |
| `PAPERLESS_GEMINI_OCR_PROMPT_FILE` | – | Path to your own prompt. |
| `PAPERLESS_GEMINI_OCR_BASE_URL` | Google | API base URL, for proxies and tests. |

### The trade-off behind `LOCAL_OCR`

With `fallback`, a scan's archive PDF has no text layer: Paperless' search
works on the model's text, but searching inside the downloaded PDF does not.
In exchange Tesseract, usually the slowest step of an import, is skipped.
With `always` you keep the text layer and the old import time. Turning pages
is then left to OCRmyPDF (`PAPERLESS_OCR_ROTATE_PAGES`, on by default); the
model's finding is only used when that setting is off.

### Limits

Files far outside what a scanner produces are not sent to the model, or only
in reduced form: a rendered page has at most 5000 pixels on its longer edge,
an image with more than 120 megapixels or a TIFF with more than 2000 frames
is imported with local OCR only and tagged, and a PDF page whose content
needs unusual effort to analyse is rendered instead of being taken apart.

The Gemini API refuses a page now and then. An answer cut off as
`RECITATION` (pages with standard texts such as insurance terms, court forms
or statutes; about one page in sixty here) is asked for again with numbered
lines, which gets such pages read; the numbers are taken off again. A request
blocked outright (`blockReason: OTHER`, about one page in fifty here, mostly
photos of old handwritten files) turned out to depend on the exact rendering
of the page, not on its content: a refused PDF page is sent again as a
picture, and a refused page is looked at the other ways round. If it still
is not read the right way up, Tesseract reads it and the document is tagged.

### A second model for hard pages

With `PAPERLESS_GEMINI_OCR_ESCALATION_MODEL` set, the first model adds one
line to its answer: the scripts of the handwriting on the page, in English
(`HANDWRITING: Hebrew`, or `none`; a signature or initials alone count as
none). Pages with handwriting in one of `ESCALATION_SCRIPTS` are then read
once more by the second model. Without a second model the request and the
handling of the answer stay exactly as before.

The model's own report decides, not the share of Hebrew letters in its text:
in the measurement below, printed Hebrew pages had 75 to 99 percent Hebrew
letters and no handwriting, and the model reported `none` for all six.

The second model gets the same page as the first (as a picture if the PDF
page was refused), turned the way the first reading confirmed as upright,
with the same prompt and the same checks for rotated pages. Its text
replaces the first one if it holds text, not just notes, and the second
model did not read the page turned while the first read it upright; that
last rule does not hold for a first reading that is empty or only says the
page could not be read.
Otherwise, and if it fails or runs out of time, the first reading stays: a
second reading can only make a page better.

Notes are what the models write in square brackets about the page: labels
and remarks without digits (`[unleserlich]`, `[Stempel]`,
`[am linken Rand:]`), boxes (`[ ]`, `[X]`), column labels (`[Spalte 2]`)
and remarks on what could not be read (`[2 Wörter unleserlich]`). In doubt
a bracket counts as a note: that only ever sends a page the safe way, while
a note taken for text would skip local OCR and the review tag.

With `ESCALATE_FAILED` (on by default), a page the first model could not
read goes to the second model before Tesseract takes over: a page refused
after the workarounds above, a failed request, and a page the first model
called empty although it has text (its own text layer, or what the quick
Tesseract look finds). Only if the second model fails as well, or reads
nothing but notes, does the page count as failed; the document's note then
names both reasons. If the second model calls the page empty, the check
for empty pages has the last word, as it has for the first model.

A page the first model marks as illegible as a whole, with nothing but
notes such as `[Seite nicht zuverlässig lesbar]`, is read once more as
well. That check does not see such a page, as its text is not empty. The
second model's text is taken if it holds text; if not, the page keeps the
first reading, as it would have without a second model. In the measurement
below this happened on 2 of 40 pages, and the second model could not read
either of them.

The second model starts once the first has been through every page of the
document, so a slow or unavailable second model can cost a page its second
reading, never its first. Everything stays within the document's time
limit, which is not extended. The log line of every document then also
says how many pages the second model read again, how many it got after a
failure of the first, how long that took, how many of its readings were
taken, and its requests and tokens, for example:

```
Gemini OCR: 2 page(s), 2 read by gemini-3.8-flash in 21.4 s (2 request(s), 3610 input / 980 output tokens), gemini-4-hydrogen: 1 read again, 0 after a failure in 9.8 s (1 taken, 1 request(s), 1906 input / 1311 output tokens), 0 with embedded text, 0 failed; import parsing took 22.0 s
```

Requests count whether or not they brought a reading, each once, so a page
both models failed on shows up in both counts. The token counts can miss
some answers that were thrown away on the way, such as one cut off and
asked for again; those show only in the requests.

The debug log has a line per page sent to the second model, with the
reason (`handwriting: hebrew` from the settings, `illegible` or `failed`;
never the model's own words) and what came of it.

## Speed and cost

Measured on a small VPS with `gemini-3.8-flash`: a single scanned page takes
3 to 6 seconds, and the pages of a document are read side by side, so a
six-page scan took 11 seconds. A page used about 1,650 input tokens and 200
to 1,100 output tokens, depending on how much text is on it.

### The second model, measured

On 2 December 2026, 41 scanned pages from 16 of our own documents (Israeli
receipts, forms and letters with Hebrew handwriting; printed Hebrew and
German handwriting as controls) were read by `gemini-3.8-flash` the way the
plugin does it, and then by `gemini-4-hydrogen`:

- Flash answered with the handwriting line on all 40 pages it read and
  reported Hebrew handwriting on 14. None of the six printed Hebrew pages
  was flagged; German handwriting came back as `Latin`.
- Cost per page at list prices: Flash 0.37 US cents on average, Hydrogen
  1.53. On the 14 flagged pages Flash 0.40 and Hydrogen 1.72, so a flagged
  page costs about 2.1 cents instead of 0.4. Hydrogen thinks even at `low`
  (median 855 thinking tokens per page, Flash none), which is most of the
  difference. Flash's price is introductory until 31 December 2026 and
  doubles after that; Hydrogen's stays.
- Hydrogen mostly took 4 to 20 seconds per page, Flash 3 to 27.
- Checked against the page image on three flagged pages, Hydrogen got
  numbers and content right where Flash did not: a plumber's invoice Flash
  turned into nonsense, class and date on a 1962 certificate, a licence
  plate number Flash dropped a digit of. Where a handwritten name was hard
  to read, Flash wrote a plausible but wrong name all three times, Hydrogen
  marked it as illegible.
- A German handwritten page Flash refused three times (`SAFETY`) was read by
  Hydrogen (3 cents, 47 seconds).

Google's Flex tier (half the price, a target latency of 1 to 15 minutes, 503
or 429 when capacity is short) does not fit an import that has to finish
within its time limit. It would only suit a separate job that reads pages
again later, and would save less than a cent per flagged page; the plugin
does not use it.

## Development

```bash
uv venv && uv pip install -e ".[test]"
.venv/bin/python -m pytest
```

The unit tests need `pdftotext` and `pdftoppm` (poppler); a few also use
`tesseract` and are skipped without it. They run against
stand-ins for the Paperless modules; `integration/` holds the tests against a
real Paperless-ngx container.

## License

MIT
