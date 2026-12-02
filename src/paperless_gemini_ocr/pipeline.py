"""Read all scan pages of one document at the same time and put the text together."""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

from .gemini import Escalation
from .gemini import GeminiClient
from .gemini import GeminiError
from .gemini import PageResult
from .pages import AnalysisError
from .pages import load_payload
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

# What the models write for what they could not read: unleserlich,
# nicht zuverlässig lesbar, illegible, not reliably legible, and in Hebrew
# only a negation as a word of its own (also with ו or ש in front) before
# קריא or ברור, as קריאה alone is "a reading": לא קריא, אינן קריאות.
_ILLEGIBLE_WORDS = (
    r"unleserlich|lesbar|legible|unreadable"
    r"|\b[וש]?(?:לא|בלתי|אינו|אינה|אינם|אינן)\s+(?:קריא|ברור)"
)

# Notes in square brackets are not text of the page by themselves: labels
# and remarks without digits ([unleserlich], [Stempel], [am linken Rand:],
# [page not reliably legible]), boxes ([ ], [X]), column labels
# ([Spalte 2]) and remarks on what could not be read ([2 Wörter
# unleserlich]). Other brackets with digits ([A-102], [handschriftlich: 19])
# hold text. In doubt a bracket counts as a note: that only sends a page
# down the safe path (the first reading stays, or local OCR and the review
# tag take over), while a note taken for text would skip both. The models
# write more notes than the prompts name, so a list of known ones would not
# do.
_NOTE = re.compile(
    r"\[(?:[^\[\]\n\d]{0,80}"
    r"|(?:column|spalte|col|עמודה)\.?\s*\d{1,3}\s*:?\s*"
    # Up to 80 characters with one of those words anywhere in them.
    rf"|(?=[^\[\]\n]{{0,80}}\])[^\[\]\n]*?(?:{_ILLEGIBLE_WORDS})[^\[\]\n]*)\]",
    re.IGNORECASE,
)


@dataclass
class DocumentResult:
    # Keyed by 1-based page number; only pages of kind "gemini" appear.
    results: dict[int, PageResult] = field(default_factory=dict)
    failures: dict[int, str] = field(default_factory=dict)
    # Time the first model took for all pages.
    seconds: float = 0.0
    # Pages the second model was asked to read, whatever came of it, and the
    # time that took.
    escalations: dict[int, Escalation] = field(default_factory=dict)
    second_seconds: float = 0.0
    # Readings whose text was not used (a page called empty that has text):
    # their requests and tokens still count.
    dropped: list[PageResult] = field(default_factory=list)
    # The document's time limit as a time.monotonic() value, once reading began.
    deadline: float = 0.0
    # The first model's requests for pages it got no reading of.
    failed_attempts: int = 0

    def _billed(self) -> list[PageResult]:
        return [*self.results.values(), *self.dropped]

    def drop(self, number: int, reason: str) -> None:
        """Count a page as failed after all; its reading stays billed.

        The page's note also says what the second model made of it.
        """
        self.dropped.append(self.results.pop(number))
        escalation = self.escalations.get(number)
        if escalation is not None:
            if escalation.used:
                escalation.used = False
                escalation.error = reason
                if escalation.first_failure:
                    # A rescue: why the first model failed comes first.
                    reason = f"{escalation.first_failure}; {escalation.model}: {reason}"
            elif escalation.error:
                reason = f"{reason}; {escalation.model}: {escalation.error}"
        self.failures[number] = reason

    @property
    def attempts(self) -> int:
        """The first model's requests, failed ones included."""
        return sum(r.attempts for r in self._billed()) + self.failed_attempts

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self._billed())

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens + r.thinking_tokens for r in self._billed())

    @property
    def escalated_used(self) -> int:
        """Pages whose text comes from the second model."""
        return sum(1 for e in self.escalations.values() if e.used)

    @property
    def read_again(self) -> int:
        """Pages the first model read and the second model was asked to read once more."""
        return sum(1 for e in self.escalations.values() if e.reason != RESCUE)

    @property
    def rescue_tries(self) -> int:
        """Pages the first model could not read that went to the second model."""
        return sum(1 for e in self.escalations.values() if e.reason == RESCUE)

    @property
    def rescued(self) -> int:
        """Pages only the second model could read."""
        return sum(1 for e in self.escalations.values() if e.reason == RESCUE and e.used)

    @property
    def escalated_attempts(self) -> int:
        return sum(e.attempts for e in self.escalations.values())

    @property
    def escalated_input_tokens(self) -> int:
        return sum(e.input_tokens for e in self.escalations.values())

    @property
    def escalated_output_tokens(self) -> int:
        return sum(e.output_tokens for e in self.escalations.values())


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
) -> tuple[PageResult, tuple[bytes, str]]:
    """One model's reading of a page, refusals worked around where possible.

    Returns the result and the payload it was read from: the page as
    loaded, or its picture when the API refused the PDF page.
    """
    used = (data, mime_type)
    if not cfg.reread_rotated:
        result = client.transcribe(data, mime_type, prompt, deadline)
    elif page.source_pdf is not None and mime_type == "application/pdf":
        try:
            result = _read_page(
                client,
                data,
                mime_type,
                prompt,
                deadline,
                search_when_refused=False,
            )
        except GeminiError as refused:
            if not refused.blocked:
                raise
            # What the API refuses is one particular rendering of the
            # page. Sent as a picture, the same page often gets through
            # (10 of 18 refused pages did).
            try:
                picture, picture_mime = load_payload(
                    page,
                    replace(cfg, page_input="image"),
                    workdir,
                    deadline,
                )
                result = _read_page(client, picture, picture_mime, prompt, deadline)
                result.attempts += refused.attempts
                used = (picture, picture_mime)
            except GeminiError as again:
                again.attempts += refused.attempts
                raise
            except Exception as e:
                # No picture to be had (too large, rendering failed):
                # the PDF page turned the other ways round is still worth a look.
                logger.debug("Refused page could not be sent as a picture: %s", type(e).__name__)
                result = _read_page(
                    client,
                    data,
                    mime_type,
                    prompt,
                    deadline,
                    known_refusal=refused,
                )
    else:
        result = _read_page(client, data, mime_type, prompt, deadline)
    if not result.text and len(page.embedded_text) >= _TEXT_LAYER_CHARS:
        error = GeminiError(
            "the model found no text on a page whose own text layer has some",
            retryable=False,
            attempts=result.attempts,
        )
        error.spent = result
        raise error
    return result, used


def escalation_reason(result: PageResult, cfg: Config) -> str | None:
    """Why the second model should read this page as well, or None.

    The reason names the configured scripts that matched, or says that the
    first model could make out nothing; never what the model wrote: it goes
    to the log.
    """
    scripts = result.handwriting or ()
    if scripts:
        if "any" in cfg.escalation_scripts:
            return "handwriting"
        hits = [
            wanted
            for wanted in cfg.escalation_scripts
            if any(re.search(rf"\b{re.escape(wanted)}\b", script) for script in scripts)
        ]
        if hits:
            return f"handwriting: {', '.join(hits)}"
    # Nothing but notes on what it could not read, such as
    # [page not reliably legible]: the parser's check of empty pages does
    # not see such a page, so it gets its second look here.
    if cfg.escalate_failed and not has_text(result.text) and _ILLEGIBLE.search(result.text):
        return ILLEGIBLE
    return None


_ILLEGIBLE = re.compile(_ILLEGIBLE_WORDS, re.IGNORECASE)
ILLEGIBLE = "illegible"


def _read_nothing(text: str) -> bool:
    """Empty, or nothing but notes on what could not be read."""
    return not has_text(text) and (not text.strip() or bool(_ILLEGIBLE.search(text)))


def has_text(text: str) -> bool:
    """Whether a transcription holds more than notes like ``[unleserlich]``."""
    # A letter or digit; underscores are lines to write on.
    return bool(re.search(r"[^\W_]", _NOTE.sub(" ", text)))


def _charge(escalation: Escalation, result: PageResult) -> None:
    escalation.attempts = result.attempts
    escalation.seconds = result.seconds
    escalation.input_tokens = result.input_tokens
    escalation.output_tokens = result.output_tokens + result.thinking_tokens


def _charge_failure(escalation: Escalation, e: GeminiError, started: float) -> None:
    if e.spent is not None:
        _charge(escalation, e.spent)
    escalation.attempts = e.attempts
    escalation.seconds = time.monotonic() - started
    escalation.error = f"{e} after {e.attempts} attempt(s)"


def _second_reading(
    second: GeminiClient,
    first: PageResult,
    used: tuple[bytes, str],
    prompt: str,
    cfg: Config,
    deadline: float,
    escalation: Escalation,
) -> PageResult:
    """The page read once more by the second model, the right way up.

    It sees the same payload as the first model, turned the way the first
    reading confirmed as upright. Its text is taken when it read text, not
    just notes like ``[unleserlich]``, and did not read the page turned while
    the first read it upright, unless the first reading is empty or only
    says the page could not be read. Otherwise, and whatever goes
    wrong, the first reading stays: a second reading can only make a page
    better, and an empty one stays empty for the parser's check. The first
    model's requests and tokens stay on the result, the second model's go
    to ``escalation``.
    """
    turn = first.rotation if first.rotation_confirmed and first.rotation else 0
    started = time.monotonic()
    try:
        data, mime_type = turn_payload(*used, turn) if turn else used
        if cfg.reread_rotated:
            again = _read_page(second, data, mime_type, prompt, deadline)
        else:
            again = second.transcribe(data, mime_type, prompt, deadline)
    except GeminiError as e:
        escalation.attempts = e.attempts
        escalation.seconds = time.monotonic() - started
        escalation.error = f"{e} after {e.attempts} attempt(s)"
        return first
    except Exception as e:
        # Turning the payload or something unforeseen; only the kind is kept.
        escalation.seconds = time.monotonic() - started
        escalation.error = type(e).__name__
        return first
    _charge(escalation, again)
    if not has_text(again.text):
        escalation.error = "no text"
        return first
    if first.upright and not again.upright and not _read_nothing(first.text):
        # A first reading that holds anything is worth more than one that
        # may have been read turned.
        escalation.error = "gave no rotation" if again.rotation is None else "read the page turned"
        return first
    escalation.used = True
    result = replace(first, text=again.text)
    if again.upright:
        result.rotation = (turn + again.rotation) % 360
        result.rotation_confirmed = again.rotation_confirmed or (first.rotation_confirmed and again.rotation == 0)
    return result


def _rescue(
    second: GeminiClient,
    page: Page,
    parked: tuple[Path, str],
    prompt: str,
    cfg: Config,
    workdir: Path,
    deadline: float,
    failure: GeminiError,
    escalation: Escalation,
) -> PageResult:
    """A page the first model could not read, given to the second model.

    Raises when the second model fails too, with both reasons in the
    message, and when it reads only notes like ``[unleserlich]``: local OCR
    and the review tag are worth more than that. An empty page is taken; the
    parser's check of empty pages looks at it like at any other.
    """
    escalation.first_failure = f"{failure} after {failure.attempts} attempt(s)"
    started = time.monotonic()
    try:
        result, _ = _read_with(second, page, *_unpark(parked), prompt, cfg, workdir, deadline)
    except GeminiError as e:
        _charge_failure(escalation, e, started)
        raise GeminiError(
            f"{failure} after {failure.attempts} attempt(s); {cfg.escalation_model}: {e}",
            retryable=False,
            attempts=e.attempts,
        ) from e
    except Exception as e:
        escalation.seconds = time.monotonic() - started
        escalation.error = type(e).__name__
        raise failure from e
    _charge(escalation, result)
    if result.text and not has_text(result.text):
        escalation.error = "only notes, no text"
        raise GeminiError(
            f"{failure} after {failure.attempts} attempt(s); {cfg.escalation_model}: only notes, no text",
            retryable=False,
            attempts=result.attempts,
        )
    escalation.used = True
    # The first model's requests count with its failure.
    return replace(
        result,
        attempts=0,
        seconds=0.0,
        input_tokens=0,
        output_tokens=0,
        thinking_tokens=0,
    )


def _park(workdir: Path, number: int, payload: tuple[bytes, str]) -> tuple[Path, str]:
    """Keep a page's payload on disk until the second model's turn.

    The copy ``load_payload`` made of a PDF page is gone once read, and a
    document's worth of pages waiting in memory could exhaust the worker.
    """
    path = workdir / f"gemini-ocr-second-{number}"
    path.write_bytes(payload[0])
    return path, payload[1]


def _unpark(parked: tuple[Path, str]) -> tuple[bytes, str]:
    path, mime_type = parked
    try:
        return path.read_bytes(), mime_type
    finally:
        _drop(path)


def _drop(path: Path) -> None:
    """Delete a parked payload; a file that will not go is left to the temp folder's cleanup."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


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
    second: GeminiClient | None = None,
) -> DocumentResult:
    """Send every page of kind "gemini" to the model.

    With a second model configured, pages the first model could not read go
    to it before they count as failed, and pages with handwriting in one of
    the chosen scripts are read by it once more. Both happen after the first
    model has been through every page, so a slow second model never keeps a
    page from being read at all.

    Never raises: whatever goes wrong, for one page or for all of them, ends
    up in ``failures``.
    """
    todo = [p for p in pages if p.kind == "gemini"]
    outcome = DocumentResult()
    if not todo:
        return outcome

    started = time.monotonic()
    deadline = started + cfg.document_timeout
    outcome.deadline = deadline
    own_client = client is None
    own_second = False
    try:
        prompt = load_prompt(cfg)
        client = client or GeminiClient(cfg)
    except Exception as e:
        if own_client:
            _close(client)
        for page in todo:
            outcome.failures[page.number] = f"setup failed ({type(e).__name__})"
        return outcome
    if not cfg.escalation_model:
        second = None
    elif second is None:
        try:
            second = GeminiClient(cfg.second_reader())
            own_second = True
        except Exception as e:
            # Only the second readings are lost.
            logger.warning(
                "Gemini OCR: second model %s not available (%s)",
                cfg.escalation_model,
                type(e).__name__,
            )

    by_number = {page.number: page for page in todo}
    # Work for the second model, kept until the first one is done: what the
    # failure said and the page as loaded, or the reason and the payload
    # read; payloads on disk.
    rescues: dict[int, tuple[str, int, tuple[Path, str]]] = {}
    rereads: dict[int, tuple[str, tuple[Path, str]]] = {}
    # The first model's requests for pages it could not read.
    failed_attempts: dict[int, int] = {}

    def park(number: int, payload: tuple[bytes, str]) -> tuple[Path, str] | None:
        try:
            return _park(workdir, number, payload)
        except Exception as e:
            logger.debug("Page %d not kept for the second model: %s", number, type(e).__name__)
            return None

    def read(page: Page) -> PageResult:
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            raise GeminiError("document time limit reached", retryable=False, attempts=0)
        data, mime_type = load_payload(page, cfg, workdir, deadline)
        try:
            result, used = _read_with(client, page, data, mime_type, prompt, cfg, workdir, deadline)
        except GeminiError as failure:
            if failure.spent is not None:
                # An answer turned down, billed all the same.
                outcome.dropped.append(failure.spent)
            else:
                failed_attempts[page.number] = failure.attempts
            if second is not None and cfg.escalate_failed:
                parked = park(page.number, (data, mime_type))
                if parked is not None:
                    # Only what the failure said: the exception itself holds
                    # on to the request through its traceback.
                    rescues[page.number] = (str(failure), failure.attempts, parked)
            raise
        reason = escalation_reason(result, cfg) if second is not None else None
        if reason is not None:
            parked = park(page.number, used)
            if parked is not None:
                rereads[page.number] = (reason, parked)
        return result

    def read_again(number: int) -> PageResult:
        """The second model's turn; raises only for a page that stays failed."""
        page = by_number[number]
        if number in rescues:
            said, attempts, parked = rescues[number]
            failure = GeminiError(said, retryable=False, attempts=attempts)
            if deadline - time.monotonic() <= 1:
                _drop(parked[0])
                raise failure
            escalation = Escalation(model=cfg.escalation_model, reason=RESCUE)
            outcome.escalations[number] = escalation
            return _rescue(second, page, parked, prompt, cfg, workdir, deadline, failure, escalation)
        reason, parked = rereads[number]
        first = outcome.results[number]
        if deadline - time.monotonic() <= 1:
            _drop(parked[0])
            return first
        escalation = Escalation(model=cfg.escalation_model, reason=reason)
        outcome.escalations[number] = escalation
        return _second_reading(second, first, _unpark(parked), prompt, cfg, deadline, escalation)

    try:
        _run(todo, lambda page: page.number, read, outcome, cfg)
        outcome.seconds = time.monotonic() - started
        # The second model's turn: pages that have no text yet first, then
        # the ones read again, each in page order.
        later = sorted(n for n in rescues if n in outcome.failures) + sorted(
            n for n in rereads if n in outcome.results
        )
        if later:
            second_started = time.monotonic()
            _run(later, lambda number: number, read_again, outcome, cfg)
            outcome.second_seconds = time.monotonic() - second_started
    except Exception as e:
        for page in todo:
            if page.number not in outcome.results:
                outcome.failures.setdefault(page.number, type(e).__name__)
    finally:
        if own_client:
            _close(client)
        if own_second:
            _close(second)
    outcome.failed_attempts = sum(failed_attempts.values())
    for _, _, parked in rescues.values():
        _drop(parked[0])
    for _, parked in rereads.values():
        _drop(parked[0])
    _log_escalations(outcome.escalations)
    if not outcome.seconds:
        outcome.seconds = time.monotonic() - started
    return outcome


@dataclass
class _Failed:
    """A page's failure as text; ``said`` is None when only the kind is known."""

    said: str | None
    kind: str


def _run(items: list, number_of, work, outcome: DocumentResult, cfg: Config) -> None:
    """``work`` for every item at the same time; results and failures go to ``outcome``."""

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
        futures = {number_of(item): pool.submit(guarded, item) for item in items}
        for number, future in futures.items():
            result = future.result()
            if isinstance(result, _Failed):
                # A page that has a reading keeps it, whatever goes wrong;
                # of an unforeseen error, an earlier, better reason stays.
                if number not in outcome.results:
                    outcome.failures[number] = result.said or outcome.failures.get(number) or result.kind
                continue
            outcome.results[number] = result
            outcome.failures.pop(number, None)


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


def _log_escalations(escalations: dict[int, Escalation]) -> None:
    for number, escalation in sorted(escalations.items()):
        logger.debug(
            "Page %d sent to %s (%s): %s",
            number,
            escalation.model,
            escalation.reason,
            "text taken" if escalation.used else (escalation.error or "first reading kept"),
        )


def rescue_pages(
    pages: list[Page],
    numbers: list[int],
    outcome: DocumentResult,
    cfg: Config,
    workdir: Path,
    deadline: float,
    second: GeminiClient | None = None,
) -> None:
    """Give pages found unread after the model run to the second model.

    For the parser's check of pages the first model called empty: where the
    page turns out to have text after all, the second model gets a look
    before local OCR text is used. A page it reads moves from ``failures``
    to ``results``; otherwise its failure names both reasons. Never raises.
    """
    # A page the second model has read already is not sent to it again.
    numbers = [n for n in numbers if n in outcome.failures and n not in outcome.escalations]
    if not numbers or not cfg.escalation_model or not cfg.escalate_failed:
        return
    if deadline - time.monotonic() <= 1:
        return
    by_number = {page.number: page for page in pages}
    own_second = second is None
    try:
        prompt = load_prompt(cfg)
        second = second or GeminiClient(cfg.second_reader())
    except Exception as e:
        logger.debug("Second model not available for a rescue: %s", type(e).__name__)
        return

    def rescue(number: int) -> None:
        if deadline - time.monotonic() <= 1:
            # Its turn came too late: the page stays as it is.
            return
        failure = outcome.failures[number]
        escalation = Escalation(model=cfg.escalation_model, reason=RESCUE, first_failure=failure)
        outcome.escalations[number] = escalation
        started = time.monotonic()
        try:
            data, mime_type = load_payload(by_number[number], cfg, workdir, deadline)
            result, _ = _read_with(second, by_number[number], data, mime_type, prompt, cfg, workdir, deadline)
        except GeminiError as e:
            _charge_failure(escalation, e, started)
            outcome.failures[number] = f"{failure}; {cfg.escalation_model}: {escalation.error}"
            return
        except Exception as e:
            escalation.seconds = time.monotonic() - started
            escalation.error = type(e).__name__
            return
        _charge(escalation, result)
        if not has_text(result.text):
            escalation.error = "no text either"
            outcome.failures[number] = f"{failure}; {cfg.escalation_model} found no text either"
            return
        escalation.used = True
        # The first model's reading of the page is kept in ``dropped``.
        outcome.results[number] = replace(
            result,
            attempts=0,
            seconds=0.0,
            input_tokens=0,
            output_tokens=0,
            thinking_tokens=0,
        )
        del outcome.failures[number]

    rescue_started = time.monotonic()
    try:
        with ThreadPoolExecutor(
            max_workers=min(cfg.concurrency, len(numbers)),
            thread_name_prefix="gemini-ocr",
        ) as pool:
            for future in [pool.submit(rescue, number) for number in numbers]:
                try:
                    future.result()
                except Exception as e:
                    logger.debug("Rescue of a page failed: %s", type(e).__name__)
    except Exception as e:
        logger.debug("Rescue not possible: %s", type(e).__name__)
    finally:
        if own_second:
            _close(second)
        outcome.second_seconds += time.monotonic() - rescue_started
    _log_escalations({n: e for n, e in outcome.escalations.items() if n in numbers})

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
