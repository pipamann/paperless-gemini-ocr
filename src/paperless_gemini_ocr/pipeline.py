"""Read all scan pages of one document at the same time and put the text together."""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

from .gemini import GeminiClient
from .gemini import GeminiError
from .gemini import PageResult
from .pages import AnalysisError
from .pages import load_payload
from .pages import release_payload
from .pages import turn_payload

if TYPE_CHECKING:
    from .config import Config
    from .pages import Page

logger = logging.getLogger("paperless.parsing.gemini_ocr")

# A page with at least this much text of its own (a scanner's text layer) is
# not believed to be empty just because the model says so.
_TEXT_LAYER_CHARS = 50

# Why the second model reads a page the first one could not read.
RESCUE = "failed"

# A note in square brackets, such as [illegible] or [Stempel].
_NOTE = re.compile(r"\[[^\[\]\n]{0,80}\]")


@dataclass
class Usage:
    """One model's requests and tokens for a document, and the time it took."""

    attempts: int = 0
    input_tokens: int = 0
    # Output and thinking together, as both are billed alike.
    output_tokens: int = 0
    seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def count(self, done: PageResult | GeminiError) -> None:
        """Add a reading, or the requests of a failure, whose tokens are unknown."""
        with self._lock:
            self.attempts += done.attempts
            if isinstance(done, PageResult):
                self.input_tokens += done.input_tokens
                self.output_tokens += done.output_tokens + done.thinking_tokens


@dataclass
class DocumentResult:
    # Keyed by 1-based page number; only pages of kind "gemini" appear.
    results: dict[int, PageResult] = field(default_factory=dict)
    failures: dict[int, str] = field(default_factory=dict)
    # Pages the first model read as a picture, the API having refused the PDF page.
    pictures: set[int] = field(default_factory=set)
    first: Usage = field(default_factory=Usage)
    second: Usage = field(default_factory=Usage)
    # Pages the second model read once more, pages without text it read,
    # pages whose text is now its reading, and of those the ones without
    # text before.
    read_again: int = 0
    rescue_tries: int = 0
    taken: int = 0
    rescued: int = 0


def load_prompt(cfg: Config) -> str:
    if cfg.prompt_file:
        try:
            text = Path(cfg.prompt_file).read_text(encoding="utf-8").strip()
            if text:
                return text
            logger.warning("Prompt file %s is empty, using the built-in prompt", cfg.prompt_file)
        except (OSError, UnicodeError) as e:
            logger.warning(
                "Prompt file %s not readable (%s), using the built-in prompt",
                cfg.prompt_file,
                type(e).__name__,
            )
    return resources.files(__package__).joinpath("prompt.txt").read_text(encoding="utf-8").strip()


def _read_page(
    client: GeminiClient,
    data: bytes,
    mime_type: str,
    prompt: str,
    deadline: float,
    *,
    search_when_refused: bool = True,
    known_refusal: GeminiError | None = None,
) -> PageResult:
    """Read a page, and read it again the right way up when it is not.

    A page the model reports as rotated is turned by that much and read
    again. If the new reading reports the page as upright, its text is taken
    and the rotation counts as confirmed. If it reports another rotation (the
    model mixes up 90 and 270), the page is turned on; no way round is read
    twice, so a page costs four requests at most.

    The API now and then refuses one particular view of a page outright
    (``blockReason``) and accepts the same page turned. A refused page is
    therefore looked at the other ways round as well, and counts as read only
    if one of them is confirmed as upright. ``search_when_refused=False``
    leaves that out: the caller has another view of the page to try first.
    ``known_refusal`` is the refusal the caller already got for the page as
    it is; that request is not sent again.

    Apart from that the first reading stays whatever goes wrong on the way:
    reading again can only make a page better.
    """
    readings: dict[int, PageResult] = {}
    tried: set[int] = set()
    refused: GeminiError | None = None
    failed_attempts = 0

    def look(turn: int) -> PageResult | None:
        """Reading of the page turned clockwise by ``turn``; None if that view failed."""
        nonlocal refused, failed_attempts
        tried.add(turn)
        view, view_mime = data, mime_type
        if turn:
            try:
                view, view_mime = turn_payload(data, mime_type, turn)
            except Exception as e:
                # Nothing was sent, so nothing counts as an attempt.
                logger.debug("Turning a page by %d failed: %s", turn, type(e).__name__)
                return None
        try:
            readings[turn] = client.transcribe(view, view_mime, prompt, deadline)
        except GeminiError as e:
            if turn == 0:
                if not e.blocked:
                    raise
                refused = e
            failed_attempts += e.attempts
            return None
        except Exception as e:
            if turn == 0:
                raise
            failed_attempts += 1
            logger.debug("Reading a page turned by %d failed: %s", turn, type(e).__name__)
            return None
        return readings[turn]

    at, current = 0, None
    if known_refusal is not None:
        tried.add(0)
        refused = known_refusal
        failed_attempts += known_refusal.attempts
    else:
        current = look(0)
    if current is None and not search_when_refused:
        raise refused
    # The turn at which the page was read as upright, once that has happened.
    upright: int | None = None
    while True:
        if current is not None and current.rotation == 0:
            upright = at
            break
        reported = current is not None and current.rotation in (90, 180, 270)
        turn = (at + current.rotation) % 360 if reported else None
        if turn is None or turn in tried:
            # No way round to go by. The others are worth a look when the
            # model keeps reporting a rotation, or when there is no reading
            # to keep because the page as it is was refused.
            if not reported and refused is None:
                break
            left = [other for other in (180, 90, 270) if other not in tried]
            if not left:
                break
            turn = left[0]
        if time.monotonic() >= deadline - 1:
            break
        reading = look(turn)
        if reading is not None:
            at, current = turn, reading

    spent = list(readings.values())
    attempts = sum(r.attempts for r in spent) + failed_attempts
    first = readings.get(0)
    if upright and (readings[upright].text or not (first and first.text)):
        result = PageResult(
            text=readings[upright].text,
            rotation=upright,
            rotation_confirmed=True,
            handwriting=readings[upright].handwriting,
        )
    elif first is not None:
        result = first
    else:
        # The page as it is was refused, and no other view was read as
        # upright. What a turned view reads is not reliable enough to pass
        # as the page's text.
        refused.attempts = attempts
        raise refused
    result.attempts = attempts
    result.seconds = sum(r.seconds for r in spent)
    result.input_tokens = sum(r.input_tokens for r in spent)
    result.output_tokens = sum(r.output_tokens for r in spent)
    result.thinking_tokens = sum(r.thinking_tokens for r in spent)
    if result.handwriting is None:
        # The kept reading did not say; another view of the page may have.
        result.handwriting = next((r.handwriting for r in spent if r.handwriting is not None), None)
    return result


def _read_with(
    client: GeminiClient,
    page: Page,
    data: bytes,
    mime_type: str,
    prompt: str,
    cfg: Config,
    workdir: Path,
    deadline: float,
) -> tuple[PageResult, bool]:
    """One model's reading of a page, refusals worked around where possible.

    Also says whether the reading is of the page's picture, sent because the
    API refused the PDF page.
    """
    if not cfg.reread_rotated:
        return client.transcribe(data, mime_type, prompt, deadline), False
    if page.source_pdf is None or mime_type != "application/pdf":
        return _read_page(client, data, mime_type, prompt, deadline), False
    try:
        return _read_page(client, data, mime_type, prompt, deadline, search_when_refused=False), False
    except GeminiError as refused:
        if not refused.blocked:
            raise
        # What the API refuses is one particular rendering of the page. Sent
        # as a picture, the same page often gets through (10 of 18 refused
        # pages did).
        try:
            picture, picture_mime = load_payload(page, replace(cfg, page_input="image"), workdir, deadline)
            result = _read_page(client, picture, picture_mime, prompt, deadline)
        except GeminiError as again:
            again.attempts += refused.attempts
            raise
        except Exception as e:
            # No picture to be had (too large, rendering failed): the PDF
            # page turned the other ways round is still worth a look.
            logger.debug("Refused page could not be sent as a picture: %s", type(e).__name__)
            return _read_page(client, data, mime_type, prompt, deadline, known_refusal=refused), False
        result.attempts += refused.attempts
        return result, True


def escalation_reason(result: PageResult, cfg: Config) -> str | None:
    """Why the second model should read this page once more, or None.

    The reason names the configured scripts that matched, never what the
    model wrote: it goes to the log.
    """
    if not result.handwriting:
        return None
    if "any" in cfg.escalation_scripts:
        return "handwriting"
    named = " ".join(result.handwriting)
    hits = [wanted for wanted in cfg.escalation_scripts if re.search(rf"\b{re.escape(wanted)}\b", named)]
    return f"handwriting: {', '.join(hits)}" if hits else None


def has_text(text: str) -> bool:
    """Whether a reading holds more than notes in square brackets, such as ``[illegible]``.

    A letter or a digit is text; underscores, lines to write on, are not.
    """
    return bool(re.search(r"[^\W_]", _NOTE.sub(" ", text)))


def _close(client: GeminiClient | None) -> None:
    if client is None:
        return
    try:
        client.close()
    except Exception:
        pass


def read_pages(
    pages: list[Page],
    cfg: Config,
    workdir: Path,
    client: GeminiClient | None = None,
) -> DocumentResult:
    """Send every page of kind "gemini" to the model.

    With a second model configured, a page it may still need (one that
    failed, came back empty, or has handwriting to read once more) keeps its
    copy on disk for ``escalate_pages``.

    Never raises: whatever goes wrong, for one page or for all of them, ends
    up in ``failures``.
    """
    todo = [p for p in pages if p.kind == "gemini"]
    outcome = DocumentResult()
    if not todo:
        return outcome

    started = time.monotonic()
    deadline = started + cfg.document_timeout
    own_client = client is None
    try:
        prompt = load_prompt(cfg)
        client = client or GeminiClient(cfg)
    except Exception as e:
        if own_client:
            _close(client)
        for page in todo:
            outcome.failures[page.number] = f"setup failed ({type(e).__name__})"
        return outcome
    keep = bool(cfg.escalation_model)

    def read(page: Page) -> PageResult:
        if deadline - time.monotonic() <= 1:
            raise GeminiError("document time limit reached", retryable=False, attempts=0)
        data, mime_type = load_payload(page, cfg, workdir, deadline, keep=keep)
        try:
            result, picture = _read_with(client, page, data, mime_type, prompt, cfg, workdir, deadline)
        except GeminiError as e:
            outcome.first.count(e)
            raise
        outcome.first.count(result)
        if not result.text and len(page.embedded_text) >= _TEXT_LAYER_CHARS:
            raise GeminiError(
                "the model found no text on a page whose own text layer has some",
                retryable=False,
                attempts=result.attempts,
            )
        if picture:
            outcome.pictures.add(page.number)
        if keep and result.text.strip() and escalation_reason(result, cfg) is None:
            # Nothing left for the second model to do with this page.
            release_payload(page)
        return result

    try:
        for page, done in zip(todo, _in_parallel(todo, read, cfg)):
            if isinstance(done, _Failed):
                outcome.failures[page.number] = done.said or done.kind
            else:
                outcome.results[page.number] = done
    except Exception as e:
        for page in todo:
            if page.number not in outcome.results:
                outcome.failures.setdefault(page.number, type(e).__name__)
    finally:
        if own_client:
            _close(client)
    outcome.first.seconds = time.monotonic() - started
    return outcome


def escalate_pages(
    pages: list[Page],
    outcome: DocumentResult,
    cfg: Config,
    workdir: Path,
    deadline: float,
    second: GeminiClient | None = None,
) -> None:
    """The second model's turn, once the first model and the check of empty pages are done.

    Pages without text come first: the ones the first model could not read,
    or called empty although they have text. Then pages with handwriting in
    one of the chosen scripts are read once more. A page whose turn comes at
    the time limit (``deadline``, a ``time.monotonic()`` value) stays as it
    is. Never raises.
    """
    if not cfg.escalation_model:
        return
    jobs = [(number, RESCUE) for number in sorted(outcome.failures)] if cfg.escalate_failed else []
    for number, result in sorted(outcome.results.items()):
        reason = escalation_reason(result, cfg)
        if reason is not None:
            jobs.append((number, reason))
    if not jobs or deadline - time.monotonic() <= 1:
        return
    own_second = second is None
    try:
        prompt = load_prompt(cfg)
        second = second or GeminiClient(cfg.second_reader())
    except Exception as e:
        # Only the second readings are lost.
        logger.warning(
            "Gemini OCR: second model %s not available (%s)",
            cfg.escalation_model,
            type(e).__name__,
        )
        return
    by_number = {page.number: page for page in pages}

    def work(job: tuple[int, str]) -> PageResult | str | None:
        number, reason = job
        if deadline - time.monotonic() <= 1:
            return None
        page = by_number[number]
        if reason == RESCUE:
            return _rescue(second, page, prompt, cfg, workdir, deadline, outcome.second)
        first = outcome.results[number]
        picture = number in outcome.pictures
        return _second_reading(second, page, first, picture, prompt, cfg, workdir, deadline, outcome.second)

    started = time.monotonic()
    try:
        done = _in_parallel(jobs, work, cfg)
    except Exception as e:
        logger.debug("Second model not run: %s", type(e).__name__)
        return
    finally:
        if own_second:
            _close(second)
        outcome.second.seconds = time.monotonic() - started
    for (number, reason), result in zip(jobs, done):
        if result is None:
            # Its turn came too late.
            continue
        if reason == RESCUE:
            outcome.rescue_tries += 1
        else:
            outcome.read_again += 1
        if isinstance(result, PageResult):
            outcome.results[number] = result
            outcome.failures.pop(number, None)
            outcome.taken += 1
            outcome.rescued += reason == RESCUE
            said = "text taken"
        else:
            said = result if isinstance(result, str) else (result.said or result.kind)
            if reason == RESCUE:
                outcome.failures[number] = f"{outcome.failures[number]}; {cfg.escalation_model}: {said}"
        logger.debug("Page %d sent to %s (%s): %s", number, cfg.escalation_model, reason, said)


def _rescue(
    second: GeminiClient,
    page: Page,
    prompt: str,
    cfg: Config,
    workdir: Path,
    deadline: float,
    usage: Usage,
) -> PageResult | str:
    """A page without text, read by the second model: its reading, or why that is not taken.

    A reading counts only with text, not with notes like ``[illegible]``
    alone: local OCR and the review tag are worth more than that, as for any
    page that could not be read.
    """
    data, mime_type = load_payload(page, cfg, workdir, deadline)
    try:
        result, _ = _read_with(second, page, data, mime_type, prompt, cfg, workdir, deadline)
    except GeminiError as e:
        usage.count(e)
        raise
    usage.count(result)
    return result if has_text(result.text) else "no text"


def _second_reading(
    second: GeminiClient,
    page: Page,
    first: PageResult,
    picture: bool,
    prompt: str,
    cfg: Config,
    workdir: Path,
    deadline: float,
    usage: Usage,
) -> PageResult | str:
    """The page read once more by the second model: the new reading, or why the first stays.

    The second model sees what the first one read (the PDF page or its
    picture), turned the way the first reading confirmed as upright. Its
    reading is taken unless it is empty, or was not made the right way up
    while the first one, with text, was. A note like ``[illegible]`` does
    replace the first reading: where the first model guesses a plausible
    word in hard handwriting, the second says it cannot read it.
    """
    view = replace(cfg, page_input="image") if picture else cfg
    data, mime_type = load_payload(page, view, workdir, deadline)
    turn = first.rotation if first.rotation_confirmed and first.rotation else 0
    if turn:
        data, mime_type = turn_payload(data, mime_type, turn)
    try:
        if cfg.reread_rotated:
            again = _read_page(second, data, mime_type, prompt, deadline)
        else:
            again = second.transcribe(data, mime_type, prompt, deadline)
    except GeminiError as e:
        usage.count(e)
        raise
    usage.count(again)
    if not again.text.strip():
        return "no text"
    if first.upright and not again.upright and has_text(first.text):
        return "read the page turned" if again.rotation else "gave no rotation"
    result = replace(first, text=again.text)
    if again.upright:
        result.rotation = (turn + again.rotation) % 360
        result.rotation_confirmed = again.rotation_confirmed or (first.rotation_confirmed and again.rotation == 0)
    return result


@dataclass
class _Failed:
    """A page's failure as text; ``said`` is None when only the kind is known."""

    said: str | None
    kind: str


def _in_parallel(items: list, work, cfg: Config) -> list:
    """``work`` for every item at the same time: what each returned, in order, or its ``_Failed``."""

    def guarded(item):
        # Turned into text right here: a stored exception would keep the
        # page's bytes alive through its traceback until the pass is done.
        try:
            return work(item)
        except Exception as e:
            return _failed(e)

    with ThreadPoolExecutor(
        max_workers=min(cfg.concurrency, len(items)),
        thread_name_prefix="gemini-ocr",
    ) as pool:
        return list(pool.map(guarded, items))


def _failed(e: Exception) -> _Failed:
    """What a failed page's note says about ``e``."""
    if isinstance(e, GeminiError):
        return _Failed(f"{e} after {e.attempts} attempt(s)", type(e).__name__)
    if isinstance(e, AnalysisError):
        return _Failed(str(e), type(e).__name__)
    # Rendering, file access, anything unforeseen: the page counts as
    # failed, the document still gets imported. Only the kind of error is
    # kept; the text of a foreign exception goes into the document note
    # otherwise.
    return _Failed(None, type(e).__name__)


def assemble(
    pages: list[Page],
    outcome: DocumentResult,
    local_texts: dict[int, str] | None = None,
) -> str:
    """Document text in page order.

    Pages the model read use its text, pages with embedded text keep it, and
    pages the model failed on use ``local_texts`` (local OCR) where available.
    """
    local_texts = local_texts or {}
    parts: list[str] = []
    for page in pages:
        if page.kind == "embedded":
            text = page.embedded_text
        elif page.kind == "gemini":
            result = outcome.results.get(page.number)
            text = result.text if result is not None else local_texts.get(page.number, "")
        else:
            text = ""
        text = text.strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)
