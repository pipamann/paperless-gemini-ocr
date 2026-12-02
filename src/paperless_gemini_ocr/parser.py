"""The Paperless-ngx parser: Tesseract's parser with Gemini reading the scans.

It extends the built-in ``RasterisedDocumentParser`` so that archive PDF,
thumbnail, page count and metadata work exactly as without the plugin. Only
the text of scanned pages comes from the model, requested for all pages at
once while the local part of the import runs.

Rules it follows:

* A model failure never fails an import. The affected pages get local OCR
  text and the document is tagged, so nothing is silently worse.
* "Reprocess" on an existing document raises instead, so good text is never
  replaced by fallback text. Paperless logs the error and leaves the
  document as it was.
* Documents without scanned pages are handed to the built-in parser untouched.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from documents.parsers import ParseError
from documents.signals import document_consumption_finished
from documents.signals import document_consumption_started
from paperless.parsers.tesseract import RasterisedDocumentParser

from . import __version__
from . import state
from .config import Config
from .pages import AnalysisError
from .pages import _inherited
from .pages import analyse_pdf
from .pages import normalise_text
from .pages import pdf_page_texts
from .pages import prepare_image
from .pages import probe_text
from .pages import reads_like_text
from .pages import release_payload
from .pipeline import DocumentResult
from .pipeline import assemble
from .pipeline import escalate_pages
from .pipeline import read_pages

if TYPE_CHECKING:
    from .pages import Page

logger = logging.getLogger("paperless.parsing.gemini_ocr")

# Failed pages that are read one at a time when a forced OCR run over all of
# them gives no page boundaries. Each pass starts OCRmyPDF once.
_SINGLE_PAGE_PASSES = 20


class GeminiOcrParser(RasterisedDocumentParser):
    name: str = "Gemini OCR"
    version: str = __version__
    author: str = "pipamann"
    url: str = "https://github.com/pipamann/paperless-gemini-ocr"

    # Honours PAPERLESS_REMOTE_OCR_MODE and the workflow action for remote OCR.
    uses_remote_service: bool = True

    @classmethod
    def score(
        cls,
        mime_type: str,
        filename: str,
        path: Path | None = None,
    ) -> int | None:
        if mime_type not in cls.supported_mime_types():
            return None
        if not Config.from_env().api_key:
            # Not configured: stay invisible, the built-in parser takes over.
            return None
        return 30

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def parse(
        self,
        document_path: Path,
        mime_type: str,
        *,
        produce_archive: bool = True,
    ) -> None:
        document_path = Path(document_path)
        in_consume = state.take_consume_flag(document_path)
        cfg = Config.from_env()
        started = time.monotonic()
        workdir = Path(self.tempdir) / "gemini-ocr"
        workdir.mkdir(exist_ok=True)

        try:
            if mime_type == "application/pdf":
                pages = analyse_pdf(document_path, cfg, workdir)
            else:
                pages = prepare_image(document_path, mime_type, workdir)
        except Exception as e:
            # Own errors carry a text written for the note; of anything else
            # only the kind is kept.
            reason = str(e) if isinstance(e, AnalysisError) else type(e).__name__
            if not in_consume:
                raise ParseError(
                    f"Gemini OCR could not process the document ({reason}); "
                    "content left unchanged",
                ) from e
            self.log.warning("Gemini OCR: %s; using local OCR only", reason)
            super().parse(document_path, mime_type, produce_archive=produce_archive)
            state.set_report(state.Report(document_error=reason))
            return

        scan_pages = [p for p in pages if p.kind == "gemini"]
        if not scan_pages:
            self.log.debug(
                "Gemini OCR: no scanned pages in %d page(s), built-in parser only",
                len(pages),
            )
            super().parse(document_path, mime_type, produce_archive=produce_archive)
            return

        # The model reads the pages while the local part of the import runs.
        with ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="gemini-ocr-doc",
        ) as pool:
            future = pool.submit(read_pages, pages, cfg, workdir)
            try:
                if cfg.local_ocr == "always":
                    super().parse(
                        document_path,
                        mime_type,
                        produce_archive=produce_archive,
                    )
                    archive_from_ocr = True
                else:
                    archive_from_ocr = self._parse_local(
                        document_path,
                        mime_type,
                        produce_archive=produce_archive,
                    )
            finally:
                outcome = self._collect(future, scan_pages)

        if not outcome.failures or in_consume or (cfg.escalation_model and cfg.escalate_failed):
            # Not worth the look when a reprocess is refused anyway, unless a
            # second model may still read the failed pages.
            self._check_empty_pages(pages, outcome, workdir, first_pass_had_ocr=archive_from_ocr)
        # A second model, if there is one, gets its look before local OCR,
        # within the same time limit.
        escalate_pages(pages, outcome, cfg, workdir, started + cfg.document_timeout)
        for page in pages:
            # Copies kept for the second model; local OCR reads the document itself.
            release_payload(page)
        local_texts: dict[int, str] = {}
        if outcome.failures:
            if not in_consume:
                raise ParseError(
                    "Gemini OCR failed for page(s) "
                    f"{', '.join(str(n) for n in sorted(outcome.failures))}; "
                    "content left unchanged",
                )
            local_texts = self._local_texts(
                document_path,
                mime_type,
                pages,
                sorted(outcome.failures),
                first_pass_had_ocr=archive_from_ocr,
            )
            state.set_report(
                state.Report(total_pages=len(pages), failures=dict(outcome.failures)),
            )

        self.text = assemble(pages, outcome, local_texts)

        # Where OCRmyPDF made the archive and turns pages itself, turning
        # them again would undo that.
        if cfg.rotate != "off" and not (archive_from_ocr and self._local_ocr_rotates()):
            self._apply_rotation(
                pages,
                outcome,
                (180,) if cfg.rotate == "upside-down" else (90, 180, 270),
            )

        second = ""
        if cfg.escalation_model:
            used = outcome.second
            second = (
                f", {cfg.escalation_model}: {outcome.read_again} read again, "
                f"{outcome.rescue_tries} after a failure in {used.seconds:.1f} s "
                f"({outcome.taken} taken, {used.attempts} request(s), "
                f"{used.input_tokens} input / {used.output_tokens} output tokens)"
            )
        self.log.info(
            "Gemini OCR: %d page(s), %d read by %s in %.1f s (%d request(s), "
            "%d input / %d output tokens)%s, %d with embedded text, %d failed; "
            "import parsing took %.1f s",
            len(pages),
            len(outcome.results) - outcome.rescued,
            cfg.model,
            outcome.first.seconds,
            outcome.first.attempts,
            outcome.first.input_tokens,
            outcome.first.output_tokens,
            second,
            sum(1 for p in pages if p.kind == "embedded"),
            len(outcome.failures),
            time.monotonic() - started,
        )

    def _collect(self, future, scan_pages: list[Page]) -> DocumentResult:
        """Result of the model run; an unexpected error counts as all pages failed."""
        try:
            return future.result()
        except Exception as e:
            self.log.warning("Gemini OCR: reading failed (%s)", type(e).__name__)
            return DocumentResult(
                failures={p.number: f"{type(e).__name__}" for p in scan_pages},
            )

    # ------------------------------------------------------------------
    # Local part
    # ------------------------------------------------------------------

    def _parse_local(
        self,
        document_path: Path,
        mime_type: str,
        *,
        produce_archive: bool,
    ) -> bool:
        """Archive PDF and embedded text without running Tesseract.

        Uses the built-in parser's own OCR_MODE=off path. Should that path
        fail on an odd file, the normal path with OCR gets a try before the
        import is given up, as it would without the plugin. Returns True when
        that happened, i.e. when OCRmyPDF produced the archive.
        """
        from paperless.models import ModeChoices

        configured_mode = self.settings.mode
        self.settings.mode = ModeChoices.OFF
        try:
            super().parse(document_path, mime_type, produce_archive=produce_archive)
            return False
        except Exception as e:
            self.log.warning(
                "Gemini OCR: import without local OCR failed (%s), retrying with it",
                type(e).__name__,
            )
        finally:
            self.settings.mode = configured_mode
        self.text = None
        self.archive_path = None
        super().parse(document_path, mime_type, produce_archive=produce_archive)
        return True

    def _local_ocr_rotates(self) -> bool:
        """Whether a local OCR run turns pages (PAPERLESS_OCR_ROTATE_PAGES)."""
        from paperless.models import ModeChoices

        if self.settings.mode == ModeChoices.OFF:
            return False
        rotates = bool(getattr(self.settings, "rotate", False))
        # PAPERLESS_OCR_USER_ARGS is merged over the regular settings.
        user_args = getattr(self.settings, "user_args", None)
        if isinstance(user_args, dict) and "rotate_pages" in user_args:
            rotates = bool(user_args["rotate_pages"])
        return rotates

    def _check_empty_pages(
        self,
        pages: list[Page],
        outcome: DocumentResult,
        workdir: Path,
        *,
        first_pass_had_ocr: bool,
    ) -> None:
        """Have Tesseract take a quick look at the pages the model calls empty.

        An empty answer for a page full of text would otherwise be imported
        as an empty page without anyone noticing. Where text is already at
        hand (the page's own layer, the import's own OCR run), the look
        finds some, or the look was not possible, the page is moved to the
        failed ones: a second model gets it, and failing that it gets local
        text like any other failed page and the document is flagged. With
        local OCR switched off the model's word is all there is.
        """
        from paperless.models import ModeChoices

        empty = sorted(n for n, r in outcome.results.items() if not r.text.strip())
        if not empty or self.settings.mode == ModeChoices.OFF:
            return
        by_number = {p.number: p for p in pages}
        languages = getattr(self.settings, "language", None)
        at_hand = self._first_pass_texts(pages, empty) if first_pass_had_ocr else {}
        for number in empty:
            if reads_like_text(by_number[number].embedded_text) or reads_like_text(
                at_hand.get(number),
            ):
                reason = "the model found no text on a page that has some"
            else:
                seen = probe_text(by_number[number], workdir, languages)
                if seen is None:
                    # Not the same as an empty page: nobody has confirmed it.
                    reason = "the model found no text on the page, local OCR could not check it"
                elif reads_like_text(seen):
                    reason = "the model found no text on the page, local OCR did"
                else:
                    continue
            del outcome.results[number]
            outcome.failures[number] = reason

    def _local_texts(
        self,
        document_path: Path,
        mime_type: str,
        pages: list[Page],
        failed: list[int],
        *,
        first_pass_had_ocr: bool,
    ) -> dict[int, str]:
        """Best local text for exactly the given pages (the model failed on them).

        In rising order of preference: the text layer the page brought along
        (a scanner's own, for instance), what the import's own OCR run found,
        and a forced OCR pass over the pages that still have nothing better.
        A later source does not replace real text by a few stray characters.
        """
        by_number = {p.number: p for p in pages}
        texts = {n: by_number[n].embedded_text for n in failed}

        def take(number: int, text: str) -> None:
            if text.strip() and not (reads_like_text(texts[number]) and not reads_like_text(text)):
                texts[number] = text

        need_ocr = failed
        if first_pass_had_ocr:
            first_pass = self._first_pass_texts(pages, failed)
            for number, text in first_pass.items():
                take(number, text)
            if mime_type != "application/pdf":
                # For an image the import's own run did OCR every page. For a
                # PDF it may have skipped OCR because the file has text
                # somewhere, so text found there proves nothing for a page.
                need_ocr = [n for n in failed if not texts[n].strip()]

        if need_ocr:
            for number, text in self._ocr_failed_pages(
                document_path,
                mime_type,
                need_ocr,
                by_number,
            ).items():
                take(number, text)
        return texts

    def _first_pass_texts(self, pages: list[Page], failed: list[int]) -> dict[int, str]:
        """Text the import's own OCR run produced, per failed page."""
        if len(pages) == 1:
            return {1: self.text or ""}
        tempdir = Path(self.tempdir)
        for name in ("archive-fallback.pdf", "archive.pdf"):
            output = tempdir / name
            if output.is_file():
                per_page = pdf_page_texts(output)
                if per_page is not None and len(per_page) == len(pages):
                    return {n: normalise_text(per_page[n - 1]) for n in failed}
        return {}

    def _ocr_failed_pages(
        self,
        document_path: Path,
        mime_type: str,
        failed: list[int],
        by_number: dict[int, Page],
    ) -> dict[int, str]:
        """Run Tesseract over the failed pages only and return their text.

        A separate pass with forced OCR, because the regular modes may skip
        OCR (a PDF that already has text). It runs in parser instances of its
        own, with their own working directories: whatever they write, leave
        behind or raise cannot touch the text and the archive of this import.
        """
        from paperless.models import ModeChoices

        if self.settings.mode == ModeChoices.OFF:
            # OCR is switched off for this installation; respect that.
            return {}
        if mime_type == "application/pdf":
            return self._ocr_failed_pdf_pages(document_path, failed)

        # Images: every page has a file of its own (the image itself, or one
        # JPEG per frame of a multi-page TIFF), so each failed one is read
        # alone and its text cannot land on another page.
        texts: dict[int, str] = {}
        for number in failed:
            page = by_number[number]
            if page.payload is None or page.mime_type is None:
                continue
            try:
                with RasterisedDocumentParser() as ocr:
                    ocr.settings.mode = ModeChoices.FORCE
                    ocr.parse(page.payload, page.mime_type, produce_archive=False)
                    texts[number] = ocr.get_text() or ""
            except Exception as e:
                self.log.warning(
                    "Gemini OCR: local OCR for failed page %d failed too (%s)",
                    number,
                    type(e).__name__,
                )
        return texts

    def _ocr_failed_pdf_pages(self, document_path: Path, failed: list[int]) -> dict[int, str]:
        """Text of the given PDF pages from a forced OCR pass, keyed by page.

        A page missing from the result was not read.
        """
        limit = getattr(self.settings, "pages", None)
        if isinstance(limit, int) and limit > 0:
            # PAPERLESS_OCR_PAGES: OCR stops after that many pages, in a
            # forced run too. What lies beyond stays unread.
            failed = failed[:limit]
        try:
            per_page, whole = self._ocr_pdf_subset(document_path, failed)
        except Exception as e:
            self.log.warning(
                "Gemini OCR: local OCR for the failed pages failed too (%s)",
                type(e).__name__,
            )
            return {}
        if per_page is not None:
            return per_page
        if len(failed) > _SINGLE_PAGE_PASSES:
            # No page boundaries to go by and too many pages to read one by
            # one. The file held these pages only, so their text is kept
            # once, at the first of them.
            return {failed[0]: whole}
        # No page boundaries to go by: every page gets a pass of its own, so
        # that its text cannot land on another page.
        texts: dict[int, str] = {}
        for number in failed:
            try:
                single, _ = self._ocr_pdf_subset(document_path, [number])
            except Exception as e:
                self.log.warning(
                    "Gemini OCR: local OCR for failed page %d failed too (%s)",
                    number,
                    type(e).__name__,
                )
                continue
            texts.update(single or {})
        return texts

    def _ocr_pdf_subset(
        self,
        document_path: Path,
        numbers: list[int],
    ) -> tuple[dict[int, str] | None, str]:
        """Forced OCR over a file that holds only these pages.

        Returns the text per page, or None when the output has no usable page
        boundaries, and the text of all of them together.
        """
        import pikepdf
        from paperless.models import ModeChoices

        subset = Path(self.tempdir) / "gemini-ocr" / "failed-pages.pdf"
        with pikepdf.open(document_path) as source:
            only_these = pikepdf.Pdf.new()
            for number in numbers:
                only_these.pages.append(source.pages[number - 1])
            only_these.save(subset)
            only_these.close()

        with RasterisedDocumentParser() as ocr:
            ocr.settings.mode = ModeChoices.FORCE
            ocr.parse(subset, "application/pdf", produce_archive=False)
            whole = ocr.get_text() or ""
            per_page: list[str] | None = None
            # The built-in parser retries into a second file when its
            # first attempt fails; that one is the good one then.
            for name in ("archive-fallback.pdf", "archive.pdf"):
                output = Path(ocr.tempdir) / name
                if output.is_file():
                    found = pdf_page_texts(output)
                    if found is not None and len(found) == len(numbers):
                        per_page = found
                        break

        if len(numbers) == 1:
            return {numbers[0]: whole or normalise_text((per_page or [""])[0])}, whole
        if per_page is not None:
            mapped = {n: normalise_text(t) for n, t in zip(numbers, per_page, strict=True)}
            if any(mapped.values()) or not whole:
                return mapped, whole
        return None, whole

    # ------------------------------------------------------------------
    # Rotation
    # ------------------------------------------------------------------

    def _apply_rotation(
        self,
        pages: list[Page],
        outcome: DocumentResult,
        accepted: tuple[int, ...],
    ) -> None:
        """Turn pages upright in the archive PDF. The original is never touched."""
        # A rotation that a second reading confirmed is safe whatever its
        # angle; an unconfirmed one only where the setting accepts it.
        turns = {
            number: result.rotation
            for number, result in outcome.results.items()
            if result.rotation in accepted
            or (result.rotation_confirmed and result.rotation in (90, 180, 270))
        }
        if not turns:
            return
        if not (self.archive_path and Path(self.archive_path).is_file()):
            self.log.info(
                "Gemini OCR: page(s) %s look rotated; no archive file is produced "
                "for this document, so nothing was turned",
                ", ".join(str(n) for n in sorted(turns)),
            )
            return
        try:
            import pikepdf

            with pikepdf.open(self.archive_path, allow_overwriting_input=True) as pdf:
                if len(pdf.pages) != len(pages):
                    self.log.warning(
                        "Gemini OCR: archive has %d page(s), document %d; not rotating",
                        len(pdf.pages),
                        len(pages),
                    )
                    return
                for number, degrees in turns.items():
                    page = pdf.pages[number - 1]
                    current = int(_inherited(page.obj, "/Rotate") or 0)
                    page.obj["/Rotate"] = (current + degrees) % 360
                pdf.save(self.archive_path)
            self.log.info(
                "Gemini OCR: turned page(s) %s upright in the archive file",
                ", ".join(str(n) for n in sorted(turns)),
            )
        except Exception as e:
            self.log.warning("Gemini OCR: rotating the archive failed (%s)", type(e).__name__)


# ----------------------------------------------------------------------
# Tag and note for documents with failed pages
# ----------------------------------------------------------------------


def _review_tag(name: str):
    """The tag for flagged documents; created on first use, safe against a race.

    Call inside a savepoint: a failing query here must not poison the
    transaction of the import.
    """
    from django.db import IntegrityError
    from django.db import transaction
    from documents.models import Tag

    for _ in range(3):
        tag = Tag.objects.filter(name__iexact=name).first()
        if tag is not None:
            return tag
        try:
            with transaction.atomic():
                return Tag.objects.create(name=name, matching_algorithm=Tag.MATCH_NONE)
        except IntegrityError:
            # Another worker created it at the same moment.
            continue
    raise RuntimeError(f"tag {name!r} can neither be found nor created")


def _flag_document(document, report: state.Report) -> None:
    """Tag and note, each in its own savepoint.

    Neither may undo the import this runs inside of, and a problem with one
    must not take the other with it.
    """
    from django.db import transaction
    from documents.models import Note

    cfg = Config.from_env()
    target = getattr(document, "root_document", None) or document
    if cfg.failure_tag:
        try:
            with transaction.atomic():
                target.tags.add(_review_tag(cfg.failure_tag))
        except Exception:
            logger.exception("Gemini OCR: could not tag document %s", target.pk)
    if cfg.failure_note:
        try:
            with transaction.atomic():
                Note.objects.create(document=target, note=report.note())
        except Exception:
            logger.exception("Gemini OCR: could not add a note to document %s", target.pk)


def _on_consumption_started(sender, filename=None, **kwargs) -> None:
    state.consume_started(filename)


def _on_consumption_finished(sender, document=None, **kwargs) -> None:
    report = state.pop_report()
    if report is None or document is None:
        return
    try:
        logger.warning(
            "Gemini OCR: document %s needs review: %s",
            document.pk,
            report.note(),
        )
        _flag_document(document, report)
    except Exception:
        logger.exception("Gemini OCR: could not flag document %s", document.pk)


document_consumption_started.connect(
    _on_consumption_started,
    dispatch_uid="paperless_gemini_ocr.started",
)
document_consumption_finished.connect(
    _on_consumption_finished,
    dispatch_uid="paperless_gemini_ocr.finished",
)
