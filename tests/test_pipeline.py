from __future__ import annotations

import threading
import time

from paperless_gemini_ocr.config import Config
from paperless_gemini_ocr.gemini import GeminiError
from paperless_gemini_ocr.gemini import PageResult
from paperless_gemini_ocr.pages import analyse_pdf
from paperless_gemini_ocr.pipeline import assemble
from paperless_gemini_ocr.pipeline import load_prompt
from paperless_gemini_ocr.pipeline import read_pages

CFG = Config(api_key="k", concurrency=4)


class FakeClient:
    """Answers per page number; an exception instance is raised instead."""

    def __init__(self, answers: dict[int, object]) -> None:
        self.answers = answers
        self.prompts: list[str] = []
        self.lock = threading.Lock()
        self.calls = 0

    def transcribe(self, data, mime_type, prompt, deadline=None):
        with self.lock:
            self.calls += 1
            self.prompts.append(prompt)
            call = self.calls
        answer = self.answers.get(call, self.answers.get("default"))
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_only_scan_pages_are_sent_and_text_stays_in_page_order(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["text", "scan", "blank", "scan"]), CFG, workdir)
    client = FakeClient({"default": PageResult(text="from the model", rotation=0)})
    outcome = read_pages(pages, Config(api_key="k", concurrency=1), workdir, client)
    assert client.calls == 2
    assert sorted(outcome.results) == [2, 4]
    assert outcome.failures == {}
    assert assemble(pages, outcome) == (
        "Invoice 12345 total 99.50 EUR net\n\nfrom the model\n\nfrom the model"
    )


def test_failed_page_is_reported_and_filled_from_local_text(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["scan", "scan"]), CFG, workdir)
    client = FakeClient(
        {
            1: PageResult(text="page one", rotation=0),
            2: GeminiError("HTTP 503", retryable=True, attempts=3),
        },
    )
    outcome = read_pages(pages, Config(api_key="k", concurrency=1), workdir, client)
    assert sorted(outcome.results) == [1]
    assert outcome.failures == {2: "HTTP 503 after 3 attempt(s)"}
    assert assemble(pages, outcome, {2: "tesseract text"}) == "page one\n\ntesseract text"
    assert assemble(pages, outcome) == "page one"


def test_unexpected_error_does_not_escape(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["scan"]), CFG, workdir)
    outcome = read_pages(pages, CFG, workdir, FakeClient({"default": RuntimeError("boom")}))
    assert outcome.results == {}
    assert "RuntimeError" in outcome.failures[1]


def test_nothing_to_read(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["text"]), CFG, workdir)
    client = FakeClient({})
    outcome = read_pages(pages, CFG, workdir, client)
    assert client.calls == 0
    assert outcome.results == {}


def test_custom_prompt_file(tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Mein Prompt\n", encoding="utf-8")
    assert load_prompt(Config(prompt_file=str(prompt))) == "Mein Prompt"


def test_missing_prompt_file_falls_back_to_builtin(tmp_path):
    builtin = load_prompt(Config())
    assert "faithful OCR transcription" in builtin
    assert load_prompt(Config(prompt_file=str(tmp_path / "missing.txt"))) == builtin


def test_setup_failure_counts_as_all_pages_failed(pdf_factory, workdir, monkeypatch):
    from paperless_gemini_ocr import pipeline

    def broken(cfg):
        raise RuntimeError("no certificates")

    monkeypatch.setattr(pipeline, "GeminiClient", broken)
    pages = analyse_pdf(pdf_factory(["scan", "text", "scan"]), CFG, workdir)
    outcome = read_pages(pages, CFG, workdir)
    assert outcome.results == {}
    assert sorted(outcome.failures) == [1, 3]
    assert "setup failed" in outcome.failures[1]


def test_prompt_file_with_invalid_encoding_falls_back(tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_bytes(b"\xff\xfe broken")
    assert "faithful OCR transcription" in load_prompt(Config(prompt_file=str(prompt)))


def test_no_work_starts_after_the_document_time_limit(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["scan", "scan"]), CFG, workdir)
    client = FakeClient({"default": PageResult(text="late", rotation=0)})
    outcome = read_pages(pages, Config(api_key="k", document_timeout=0.5), workdir, client)
    assert client.calls == 0
    assert sorted(outcome.failures) == [1, 2]
    assert "time limit" in outcome.failures[1]


def test_empty_answer_is_not_believed_when_the_page_has_a_text_layer(pdf_factory, workdir):
    """A scan whose scanner found text cannot be an empty page."""
    text = "Invoice 12345 of 12 November, total 99.50 EUR net, payable within 14 days"
    pages = analyse_pdf(pdf_factory(["scan_text", "scan"], text=text), CFG, workdir)
    client = FakeClient({"default": PageResult(text="", rotation=0)})
    outcome = read_pages(pages, Config(api_key="k", concurrency=1), workdir, client)
    assert sorted(outcome.results) == [2]
    assert "no text" in outcome.failures[1]


def test_foreign_exception_text_stays_out_of_the_failures(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["scan"]), CFG, workdir)
    outcome = read_pages(pages, CFG, workdir, FakeClient({"default": RuntimeError("secret")}))
    assert outcome.failures == {1: "RuntimeError"}


def turn_of(data: bytes, mime_type: str) -> int:
    """How far a test page has been turned clockwise: /Rotate of a PDF, the dark corner of a picture."""
    import io

    if mime_type == "application/pdf":
        import pikepdf

        with pikepdf.open(io.BytesIO(data)) as pdf:
            return int(pdf.pages[0].obj.get("/Rotate", 0))
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        grey = image.convert("L")
        width, height = grey.size
        corners = {0: (20, 20), 90: (width - 20, 20), 180: (width - 20, height - 20), 270: (20, height - 20)}
        return min(corners, key=lambda turn: grey.getpixel(corners[turn]))


def one_picture(tmp_path, workdir):
    """A scan as an image file, with a dark corner top left to tell its orientation by."""
    from PIL import Image

    from paperless_gemini_ocr.pages import prepare_image

    image = Image.new("RGB", (600, 800), "white")
    image.paste((0, 0, 0), (0, 0, 120, 120))
    path = tmp_path / "scan.jpg"
    image.save(path, "JPEG", quality=95)
    return prepare_image(path, "image/jpeg", workdir)


class TurningClient:
    """Reports a page as rotated until it has been turned the right way round.

    ``needs`` is the turn (clockwise degrees) that brings the page upright;
    ``says`` maps the remaining turn to what the model reports for it.
    """

    def __init__(
        self,
        needs: int,
        says: dict[int, int] | None = None,
        fail_second: bool = False,
        refuses: tuple[int, ...] = (),
    ):
        self.needs = needs
        self.says = says or {}
        self.fail_second = fail_second
        # Turns at which the API refuses the page outright.
        self.refuses = refuses
        self.seen: list[int] = []

    def transcribe(self, data, mime_type, prompt, deadline=None):
        turned = turn_of(data, mime_type)
        self.seen.append(turned)
        if self.fail_second and len(self.seen) == 2:
            raise GeminiError("HTTP 503", retryable=True, attempts=3)
        if turned in self.refuses:
            raise GeminiError("request blocked (OTHER)", retryable=False, blocked=True)
        left = (self.needs - turned) % 360
        reported = self.says[left] if left in self.says else left
        return PageResult(text=f"read at {turned}", rotation=reported, input_tokens=10, output_tokens=5)


def one_scan(pdf_factory, workdir):
    return analyse_pdf(pdf_factory(["scan"]), CFG, workdir)


def test_upside_down_page_is_read_again_the_right_way_up(pdf_factory, workdir):
    client = TurningClient(needs=180)
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0, 180]
    assert result.text == "read at 180"
    assert (result.rotation, result.rotation_confirmed) == (180, True)
    assert result.attempts == 2
    assert (result.input_tokens, result.output_tokens) == (20, 10)


def test_upright_page_is_read_once(pdf_factory, workdir):
    client = TurningClient(needs=0)
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    assert client.seen == [0]
    assert outcome.results[1].rotation_confirmed is False


def test_sideways_page_turned_the_wrong_way_first_is_turned_on(pdf_factory, workdir):
    """The model says 270 where 90 is needed; the second reading shows it, the third is upright."""
    client = TurningClient(needs=90, says={90: 270})
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0, 270, 90]
    assert result.text == "read at 90"
    assert (result.rotation, result.rotation_confirmed) == (90, True)


def test_first_reading_stays_when_the_second_fails(pdf_factory, workdir):
    client = TurningClient(needs=180, fail_second=True)
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert outcome.failures == {}
    assert result.text == "read at 0"
    assert (result.rotation, result.rotation_confirmed) == (180, False)
    # The failed view was tried three times; that counts.
    assert client.seen == [0, 180, 90, 270]
    assert result.attempts == 6


def test_first_reading_stays_when_the_page_never_comes_upright(pdf_factory, workdir):
    """A model that always says 180: every other way round is tried once, then it ends."""
    client = TurningClient(needs=180, says={0: 180, 180: 180, 90: 180, 270: 180})
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0, 180, 90, 270]
    assert result.text == "read at 0"
    assert result.rotation_confirmed is False
    assert result.attempts == 4


def test_misleading_reports_still_end_at_the_upright_reading(pdf_factory, workdir):
    """Needs 270; the model says 180 first, then 270, then 180: the turn left over is the one."""
    client = TurningClient(needs=270, says={270: 180, 90: 270, 180: 180})
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0, 180, 90, 270]
    assert result.text == "read at 270"
    assert (result.rotation, result.rotation_confirmed) == (270, True)


def test_second_reading_can_be_switched_off(pdf_factory, workdir):
    client = TurningClient(needs=180)
    cfg = Config(api_key="k", reread_rotated=False)
    outcome = read_pages(one_scan(pdf_factory, workdir), cfg, workdir, client)
    assert client.seen == [0]
    assert outcome.results[1].rotation == 180


def test_page_refused_as_stored_is_read_when_turned_upright(tmp_path, workdir):
    """Stored upside down and refused that way; turned, it is read and reported as upright."""
    client = TurningClient(needs=180, refuses=(0,))
    outcome = read_pages(one_picture(tmp_path, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0, 180]
    assert result.text == "read at 180"
    assert (result.rotation, result.rotation_confirmed) == (180, True)
    assert result.attempts == 2


def test_refused_upright_page_stays_a_failure(tmp_path, workdir):
    """Upright as stored and refused: the turned views are read, but none of them is upright."""
    client = TurningClient(needs=0, refuses=(0,))
    outcome = read_pages(one_picture(tmp_path, workdir), CFG, workdir, client)
    assert client.seen == [0, 180, 90, 270]
    assert outcome.results == {}
    assert outcome.failures == {1: "request blocked (OTHER) after 4 attempt(s)"}


def test_refused_in_every_view_is_a_failure(tmp_path, workdir):
    client = TurningClient(needs=0, refuses=(0, 90, 180, 270))
    outcome = read_pages(one_picture(tmp_path, workdir), CFG, workdir, client)
    assert client.seen == [0, 180, 90, 270]
    assert outcome.failures == {1: "request blocked (OTHER) after 4 attempt(s)"}


def test_refused_second_view_does_not_end_the_search(tmp_path, workdir):
    """Needs 270, the model says 180 first and that view is refused: the others are tried."""
    client = TurningClient(needs=270, says={270: 180}, refuses=(180,))
    outcome = read_pages(one_picture(tmp_path, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0, 180, 90, 270]
    assert result.text == "read at 270"
    assert (result.rotation, result.rotation_confirmed) == (270, True)


def test_other_errors_are_not_worked_around_by_turning(pdf_factory, workdir):
    client = TurningClient(needs=0, fail_second=False)
    client.transcribe = lambda *a, **k: (_ for _ in ()).throw(GeminiError("HTTP 503", retryable=True, attempts=3))
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    assert outcome.failures == {1: "HTTP 503 after 3 attempt(s)"}


def test_refused_page_is_searched_on_after_an_answer_without_rotation(tmp_path, workdir):
    """Refused as stored; the first turned view answers without a rotation line; the next is upright."""
    client = TurningClient(needs=90, says={270: None}, refuses=(0,))
    outcome = read_pages(one_picture(tmp_path, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0, 180, 90]
    assert result.text == "read at 90"
    assert (result.rotation, result.rotation_confirmed) == (90, True)


def test_no_second_reading_once_the_document_time_is_up(pdf_factory, workdir):
    import time

    from paperless_gemini_ocr.pages import load_payload
    from paperless_gemini_ocr.pipeline import _read_page

    client = TurningClient(needs=180)
    page = one_scan(pdf_factory, workdir)[0]
    data, mime = load_payload(page, CFG, workdir)
    result = _read_page(client, data, mime, "prompt", time.monotonic())
    assert client.seen == [0]
    assert (result.text, result.rotation, result.rotation_confirmed) == ("read at 0", 180, False)


class PickyClient:
    """Refuses the page as a PDF and reads it as a picture."""

    def __init__(self, picture_rotation: int = 0, refuse_pictures: bool = False):
        self.picture_rotation = picture_rotation
        self.refuse_pictures = refuse_pictures
        self.seen: list[str] = []

    def transcribe(self, data, mime_type, prompt, deadline=None):
        self.seen.append(mime_type)
        if mime_type == "application/pdf" or self.refuse_pictures:
            raise GeminiError("request blocked (OTHER)", retryable=False, blocked=True)
        return PageResult(text="read as a picture", rotation=self.picture_rotation)


def test_pdf_page_refused_by_the_api_is_sent_as_a_picture(pdf_factory, workdir):
    client = PickyClient()
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    result = outcome.results[1]
    # One request with the page as PDF, no turned PDF views, then the picture.
    assert client.seen == ["application/pdf", "image/jpeg"]
    assert result.text == "read as a picture"
    assert result.attempts == 2


def test_page_refused_as_pdf_and_as_picture_is_a_failure(pdf_factory, workdir):
    client = PickyClient(refuse_pictures=True)
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    assert client.seen == ["application/pdf"] + ["image/jpeg"] * 4
    assert outcome.failures == {1: "request blocked (OTHER) after 5 attempt(s)"}


def test_refused_image_file_has_no_other_rendering_to_fall_back_on(tmp_path, workdir):
    from PIL import Image

    from paperless_gemini_ocr.pages import prepare_image

    path = tmp_path / "scan.jpg"
    Image.new("RGB", (60, 80), "white").save(path, "JPEG")
    client = PickyClient(refuse_pictures=True)
    outcome = read_pages(prepare_image(path, "image/jpeg", workdir), CFG, workdir, client)
    assert client.seen == ["image/jpeg"] * 4
    assert outcome.failures == {1: "request blocked (OTHER) after 4 attempt(s)"}


def test_refused_pdf_page_without_a_picture_is_tried_turned(pdf_factory, workdir, monkeypatch):
    """No picture can be made of the page: the PDF views turned the other ways round still are."""
    from paperless_gemini_ocr import pipeline as pipeline_module
    from paperless_gemini_ocr.pages import AnalysisError

    real_load = pipeline_module.load_payload

    def no_picture(page, cfg, workdir, deadline=None, **kwargs):
        if cfg.page_input == "image":
            raise AnalysisError("page too large to upload")
        return real_load(page, cfg, workdir, deadline, **kwargs)

    monkeypatch.setattr(pipeline_module, "load_payload", no_picture)
    client = TurningClient(needs=180, refuses=(0,))
    outcome = read_pages(one_scan(pdf_factory, workdir), CFG, workdir, client)
    result = outcome.results[1]
    # The page as stored is asked for once, not again for the turned views.
    assert client.seen == [0, 180]
    assert result.text == "read at 180"
    assert (result.rotation, result.rotation_confirmed, result.attempts) == (180, True, 2)


def test_turn_that_cannot_be_made_is_not_counted_as_a_request(tmp_path, workdir, monkeypatch):
    from paperless_gemini_ocr import pipeline as pipeline_module

    def cannot_turn(data, mime_type, degrees):
        raise OSError("no")

    monkeypatch.setattr(pipeline_module, "turn_payload", cannot_turn)
    client = TurningClient(needs=180)
    outcome = read_pages(one_picture(tmp_path, workdir), CFG, workdir, client)
    result = outcome.results[1]
    assert client.seen == [0]
    assert (result.text, result.attempts) == ("read at 0", 1)


# ---------------------------------------------------------------------------
# Second model: handwriting read again, pages without text rescued
# ---------------------------------------------------------------------------

import copy  # noqa: E402
import logging  # noqa: E402
from dataclasses import replace  # noqa: E402

import pytest  # noqa: E402

from paperless_gemini_ocr.pipeline import DocumentResult  # noqa: E402
from paperless_gemini_ocr.pipeline import Usage  # noqa: E402
from paperless_gemini_ocr.pipeline import escalate_pages  # noqa: E402
from paperless_gemini_ocr.pipeline import escalation_reason  # noqa: E402

HEBREW = Config(api_key="k", escalation_model="gemini-4-hydrogen", escalation_scripts=("hebrew",))


class Recorder:
    """A second model: records what it was sent, answers from a list in order."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen: list[tuple[int, str]] = []

    def transcribe(self, data, mime_type, prompt, deadline=None):
        self.seen.append((turn_of(data, mime_type), mime_type))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, GeminiError):
            # A fresh error each time, as from a real client: callers add to its count.
            raise GeminiError(
                str(answer),
                retryable=answer.retryable,
                attempts=answer.attempts,
                blocked=answer.blocked,
            )
        if isinstance(answer, Exception):
            raise answer
        return copy.copy(answer)


def flash(text="flash", rotation=0, handwriting=("hebrew",)):
    return PageResult(
        text=text,
        rotation=rotation,
        input_tokens=10,
        output_tokens=5,
        handwriting=handwriting,
    )


def hydrogen(text="hydrogen", rotation=0):
    return PageResult(text=text, rotation=rotation, input_tokens=20, output_tokens=8, thinking_tokens=100)


def read_both(pages, cfg, workdir, first, second, *, seconds=None):
    """What the parser does, but for its check of empty pages: the first model, then the second."""
    started = time.monotonic()
    outcome = read_pages(pages, cfg, workdir, first)
    escalate_pages(pages, outcome, cfg, workdir, started + (seconds or cfg.document_timeout), second)
    return outcome


def usage(outcome, which):
    used = getattr(outcome, which)
    return (used.attempts, used.input_tokens, used.output_tokens)


@pytest.fixture
def said(caplog):
    """What the debug line says the second model did with each page sent to it."""
    caplog.set_level(logging.DEBUG, logger="paperless.parsing.gemini_ocr")

    def lines() -> dict[int, str]:
        found = {}
        for record in caplog.records:
            message = record.getMessage()
            if message.startswith("Page ") and " sent to gemini-4-hydrogen (" in message:
                head, _, what = message.rpartition("): ")
                found[int(head.split()[1])] = f"{head.split(' (', 1)[1]}: {what}"
        return found

    return lines


def test_hebrew_handwriting_is_read_again_by_the_second_model(pdf_factory, workdir, said):
    second = Recorder(hydrogen())
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
    result = outcome.results[1]
    assert result.text == "hydrogen"
    assert second.seen == [(0, "application/pdf")]
    # Each model's requests and tokens apart, output and thinking together.
    assert (usage(outcome, "first"), usage(outcome, "second")) == ((1, 10, 5), (1, 20, 108))
    assert (outcome.read_again, outcome.rescue_tries, outcome.taken, outcome.rescued) == (1, 0, 1, 0)
    assert result.handwriting == ("hebrew",)
    assert said() == {1: "handwriting: hebrew: text taken"}


def test_handwriting_in_other_scripts_is_not_read_again(pdf_factory, workdir):
    second = Recorder(hydrogen())
    first = FakeClient({"default": flash(handwriting=("latin",))})
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, second)
    assert (second.seen, outcome.read_again) == ([], 0)
    assert outcome.results[1].text == "flash"


def test_any_script_by_default(pdf_factory, workdir):
    cfg = Config(api_key="k", escalation_model="gemini-4-hydrogen")
    pages = analyse_pdf(pdf_factory(["scan", "scan", "scan"]), CFG, workdir)
    first = FakeClient(
        {1: flash(handwriting=("latin",)), 2: flash(handwriting=()), 3: flash(handwriting=None)},
    )
    outcome = read_both(pages, replace_concurrency(cfg), workdir, first, Recorder(hydrogen()))
    assert outcome.read_again == 1
    assert [outcome.results[n].text for n in (1, 2, 3)] == ["hydrogen", "flash", "flash"]


def replace_concurrency(cfg: Config) -> Config:
    """One page after the other, so that FakeClient's call numbers are page numbers."""
    return replace(cfg, concurrency=1)


def test_without_a_second_model_nothing_is_read_again(pdf_factory, workdir):
    second = Recorder(hydrogen())
    outcome = read_both(one_scan(pdf_factory, workdir), CFG, workdir, FakeClient({"default": flash()}), second)
    assert (second.seen, outcome.read_again) == ([], 0)
    assert outcome.results[1].text == "flash"


def test_failing_second_model_keeps_the_first_reading(pdf_factory, workdir, said):
    second = Recorder(GeminiError("HTTP 503", retryable=True, attempts=3))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
    assert outcome.failures == {}
    assert outcome.results[1].text == "flash"
    assert (usage(outcome, "second"), outcome.taken) == ((3, 0, 0), 0)
    assert said() == {1: "handwriting: hebrew: HTTP 503 after 3 attempt(s)"}


def test_unexpected_error_of_the_second_model_keeps_the_first_reading(pdf_factory, workdir, said):
    second = Recorder(RuntimeError("secret detail"))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
    assert outcome.results[1].text == "flash"
    assert said() == {1: "handwriting: hebrew: RuntimeError"}


def test_empty_second_reading_does_not_replace_text(pdf_factory, workdir, said):
    second = Recorder(hydrogen(text=" \n"))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
    assert (outcome.results[1].text, outcome.taken) == ("flash", 0)
    assert said() == {1: "handwriting: hebrew: no text"}


def test_a_note_from_the_second_model_replaces_a_guess(pdf_factory, workdir):
    """Where the first model guesses at hard handwriting, the second says it cannot read it."""
    for answer in ("[page not reliably legible]", "[unleserlich] שלום"):
        second = Recorder(hydrogen(text=answer))
        outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
        assert outcome.results[1].text == answer


def test_second_reading_that_never_comes_upright_does_not_replace_an_upright_one(pdf_factory, workdir, said):
    """The second model keeps calling the page sideways; the first read it upright."""
    second = Recorder(hydrogen(rotation=90))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
    assert [turn for turn, _ in second.seen] == [0, 90, 180, 270]
    assert outcome.results[1].text == "flash"
    assert outcome.second.attempts == 4
    assert said() == {1: "handwriting: hebrew: read the page turned"}


def test_a_second_reading_without_rotation_does_not_replace_an_upright_one(pdf_factory, workdir, said):
    second = Recorder(hydrogen(rotation=None))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
    assert outcome.results[1].text == "flash"
    assert said() == {1: "handwriting: hebrew: gave no rotation"}


def test_a_first_reading_without_text_takes_the_second_however_it_was_turned(pdf_factory, workdir):
    for first_text in ("", "[page not reliably legible]", "[PAID]"):
        first = FakeClient({"default": flash(text=first_text)})
        for answer, cfg in (
            (hydrogen("שלום", rotation=None), HEBREW),
            (hydrogen("שלום", rotation=90), replace(HEBREW, reread_rotated=False)),
        ):
            outcome = read_both(one_scan(pdf_factory, workdir), cfg, workdir, first, Recorder(answer))
            result = outcome.results[1]
            assert (result.text, outcome.taken) == ("שלום", 1)
            # The page stays the way the first reading had it.
            assert result.rotation == 0


class HandwritingTurningClient(TurningClient):
    def __init__(self, needs, label, **kwargs):
        super().__init__(needs, **kwargs)
        self.label = label

    def transcribe(self, data, mime_type, prompt, deadline=None):
        result = super().transcribe(data, mime_type, prompt, deadline)
        result.text = f"{self.label} {result.text}"
        result.handwriting = ("hebrew",)
        return result


def test_second_model_reads_the_view_the_first_confirmed_as_upright(pdf_factory, workdir):
    first = HandwritingTurningClient(180, "flash")
    second = HandwritingTurningClient(180, "hydrogen")
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, second)
    result = outcome.results[1]
    assert first.seen == [0, 180]
    assert second.seen == [180]
    assert result.text == "hydrogen read at 180"
    assert (result.rotation, result.rotation_confirmed) == (180, True)


def test_second_model_gets_the_picture_when_it_refuses_the_pdf_page(pdf_factory, workdir, monkeypatch):
    """As the first model would: the picture, turned the way the first reading confirmed."""
    from paperless_gemini_ocr import pipeline as pipeline_module

    turned = []
    real_turn = pipeline_module.turn_payload

    def recording_turn(data, mime_type, degrees):
        turned.append((mime_type, degrees))
        return real_turn(data, mime_type, degrees)

    monkeypatch.setattr(pipeline_module, "turn_payload", recording_turn)
    second = PickyClient()
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, HandwritingTurningClient(180, "flash"), second)
    result = outcome.results[1]
    assert second.seen == ["application/pdf", "image/jpeg"]
    # The first model's own look at the page turned, then both views for the second.
    assert turned == [("application/pdf", 180), ("application/pdf", 180), ("image/jpeg", 180)]
    assert (result.text, outcome.taken, outcome.second.attempts) == ("read as a picture", 1, 2)
    assert (result.rotation, result.rotation_confirmed) == (180, True)


def test_second_model_may_turn_the_page_on(pdf_factory, workdir):
    """The first model called the page upright; the second finds it upside down and confirms it."""
    second = HandwritingTurningClient(180, "hydrogen")
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, FakeClient({"default": flash()}), second)
    result = outcome.results[1]
    assert second.seen == [0, 180]
    assert result.text == "hydrogen read at 180"
    assert (result.rotation, result.rotation_confirmed) == (180, True)


def test_second_reading_without_rereads_is_a_single_request(pdf_factory, workdir):
    cfg = Config(api_key="k", escalation_model="gemini-4-hydrogen", reread_rotated=False)
    second = Recorder(hydrogen(rotation=90))
    first = FakeClient({"default": flash(rotation=90, handwriting=("latin",))})
    outcome = read_both(one_scan(pdf_factory, workdir), cfg, workdir, first, second)
    assert second.seen == [(0, "application/pdf")]
    # Neither reading was upright, so the stronger one is taken; the rotation stays the first one's.
    assert (outcome.results[1].text, outcome.results[1].rotation) == ("hydrogen", 90)


class PictureWithHandwriting(PickyClient):
    def transcribe(self, data, mime_type, prompt, deadline=None):
        result = super().transcribe(data, mime_type, prompt, deadline)
        result.handwriting = ("hebrew",)
        return result


def test_second_model_gets_the_picture_when_the_pdf_page_was_refused(pdf_factory, workdir):
    second = Recorder(hydrogen())
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, PictureWithHandwriting(), second)
    assert outcome.pictures == {1}
    assert second.seen == [(0, "image/jpeg")]
    assert outcome.results[1].text == "hydrogen"


def test_page_the_first_model_failed_on_is_read_by_the_second(pdf_factory, workdir, said):
    first = FakeClient({"default": GeminiError("HTTP 503", retryable=True, attempts=3)})
    second = Recorder(hydrogen(text="rescued"))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, second)
    assert outcome.failures == {}
    assert outcome.results[1].text == "rescued"
    # The first model's failed requests count, its tokens are unknown.
    assert (usage(outcome, "first"), usage(outcome, "second")) == ((3, 0, 0), (1, 20, 108))
    assert (outcome.read_again, outcome.rescue_tries, outcome.taken, outcome.rescued) == (0, 1, 1, 1)
    assert said() == {1: "failed: text taken"}


def test_refused_page_is_rescued_through_the_same_ways_round(pdf_factory, workdir):
    """Refused by the first model as PDF and as picture; the second reads the picture."""
    first = PickyClient(refuse_pictures=True)
    second = PickyClient()
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, second)
    assert outcome.results[1].text == "read as a picture"
    assert second.seen == ["application/pdf", "image/jpeg"]
    assert (outcome.first.attempts, outcome.second.attempts) == (5, 2)


def test_page_both_models_fail_on_names_both_reasons(pdf_factory, workdir):
    first = FakeClient({"default": GeminiError("HTTP 503", retryable=True, attempts=3)})
    second = Recorder(GeminiError("request blocked (OTHER)", retryable=False, attempts=1, blocked=True))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, second)
    assert outcome.results == {}
    assert outcome.failures == {
        # The second model went the same ways round: PDF page, picture, picture turned.
        1: "HTTP 503 after 3 attempt(s); gemini-4-hydrogen: request blocked (OTHER) after 5 attempt(s)",
    }
    assert (outcome.first.attempts, outcome.second.attempts, outcome.taken) == (3, 5, 0)


def test_empty_answer_on_a_page_with_a_text_layer_goes_to_the_second_model(pdf_factory, workdir):
    text = "Invoice 12345 of 12 November, total 99.50 EUR net, payable within 14 days"
    pages = analyse_pdf(pdf_factory(["scan_text"], text=text), CFG, workdir)
    first = FakeClient({"default": flash(text="", handwriting=())})
    outcome = read_both(pages, HEBREW, workdir, first, Recorder(hydrogen(text="Invoice 12345")))
    assert outcome.results[1].text == "Invoice 12345"
    assert outcome.rescued == 1
    # The first model's answer was billed although not taken.
    assert usage(outcome, "first") == (1, 10, 5)


def test_failed_pages_are_not_rescued_when_switched_off(pdf_factory, workdir):
    first = FakeClient({"default": GeminiError("HTTP 503", retryable=True, attempts=3)})
    second = Recorder(hydrogen())
    outcome = read_both(one_scan(pdf_factory, workdir), replace(HEBREW, escalate_failed=False), workdir, first, second)
    assert second.seen == []
    assert outcome.failures == {1: "HTTP 503 after 3 attempt(s)"}


def test_no_rescue_once_the_document_time_is_up(pdf_factory, workdir):
    class Slow:
        def transcribe(self, data, mime_type, prompt, deadline=None):
            time.sleep(0.8)
            raise GeminiError("HTTP 503", retryable=True, attempts=3)

    second = Recorder(hydrogen())
    outcome = read_both(one_scan(pdf_factory, workdir), replace(HEBREW, document_timeout=1.7), workdir, Slow(), second)
    assert second.seen == []
    assert (sorted(outcome.failures), outcome.rescue_tries) == ([1], 0)


def test_setup_failure_of_the_second_model_only_costs_second_readings(pdf_factory, workdir, monkeypatch):
    from paperless_gemini_ocr import pipeline

    closed = []

    class Client:
        def __init__(self, cfg):
            if cfg.model == "gemini-4-hydrogen":
                raise RuntimeError("no second client")

        def transcribe(self, data, mime_type, prompt, deadline=None):
            return flash()

        def close(self):
            closed.append(True)

    monkeypatch.setattr(pipeline, "GeminiClient", Client)
    pages = one_scan(pdf_factory, workdir)
    outcome = read_pages(pages, HEBREW, workdir)
    escalate_pages(pages, outcome, HEBREW, workdir, time.monotonic() + 60)
    assert outcome.failures == {}
    assert (outcome.results[1].text, outcome.read_again) == ("flash", 0)
    assert closed == [True]


def test_both_own_clients_are_closed(pdf_factory, workdir, monkeypatch):
    from paperless_gemini_ocr import pipeline

    made = []

    class Client:
        def __init__(self, cfg):
            self.model = cfg.model
            self.asks_about_handwriting = bool(cfg.escalation_model)
            self.closed = False
            made.append(self)

        def transcribe(self, data, mime_type, prompt, deadline=None):
            return flash(text=self.model)

        def close(self):
            self.closed = True

    monkeypatch.setattr(pipeline, "GeminiClient", Client)
    pages = one_scan(pdf_factory, workdir)
    outcome = read_pages(pages, HEBREW, workdir)
    escalate_pages(pages, outcome, HEBREW, workdir, time.monotonic() + 60)
    assert outcome.results[1].text == "gemini-4-hydrogen"
    assert [(c.model, c.closed, c.asks_about_handwriting) for c in made] == [
        ("gemini-3.8-flash", True, True),
        ("gemini-4-hydrogen", True, False),
    ]


def test_escalation_reason():
    """The reason goes to the log: it names configured scripts, never the model's words."""
    cfg = HEBREW
    assert escalation_reason(flash(handwriting=("hebrew", "latin")), cfg) == "handwriting: hebrew"
    assert escalation_reason(flash(handwriting=("old", "hebrew", "signed", "by", "jane")), cfg) == "handwriting: hebrew"
    assert escalation_reason(flash(handwriting=("paleo-hebrew",)), cfg) == "handwriting: hebrew"
    assert escalation_reason(flash(handwriting=("hebrew",)), replace(cfg, escalation_scripts=("heb",))) is None
    assert escalation_reason(flash(handwriting=()), cfg) is None
    assert escalation_reason(flash(handwriting=None), cfg) is None
    anything = replace(cfg, escalation_scripts=("any",))
    assert escalation_reason(flash(handwriting=("latin",)), anything) == "handwriting"
    assert escalation_reason(flash(handwriting=()), anything) is None
    two = replace(cfg, escalation_scripts=("hebrew", "old arabic"))
    assert escalation_reason(flash(handwriting=("old", "arabic", "hebrew")), two) == "handwriting: hebrew, old arabic"
    hungarian = replace(cfg, escalation_scripts=("old hungarian",))
    found = flash(handwriting=("old", "persian", "old", "hungarian"))
    assert escalation_reason(found, hungarian) == "handwriting: old hungarian"


def test_a_page_found_illegible_is_not_read_again_for_that_alone(pdf_factory, workdir):
    second = Recorder(hydrogen())
    first = FakeClient({"default": flash(text="[page not reliably legible]", handwriting=())})
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, second)
    assert (second.seen, outcome.results[1].text) == ([], "[page not reliably legible]")


def test_second_readings_wait_until_every_page_is_read(pdf_factory, workdir):
    order = []

    class First(FakeClient):
        def transcribe(self, *args, **kwargs):
            order.append("first")
            return super().transcribe(*args, **kwargs)

    class Second(Recorder):
        def transcribe(self, *args, **kwargs):
            order.append("second")
            return super().transcribe(*args, **kwargs)

    pages = analyse_pdf(pdf_factory(["scan", "scan", "scan"]), CFG, workdir)
    outcome = read_both(pages, replace_concurrency(HEBREW), workdir, First({"default": flash()}), Second(hydrogen()))
    assert order == ["first"] * 3 + ["second"] * 3
    assert [outcome.results[n].text for n in (1, 2, 3)] == ["hydrogen"] * 3


def test_a_slow_second_model_never_costs_a_page_its_first_reading(pdf_factory, workdir):
    class Slow(Recorder):
        def transcribe(self, *args, **kwargs):
            time.sleep(0.8)
            return super().transcribe(*args, **kwargs)

    pages = analyse_pdf(pdf_factory(["scan", "scan", "scan"]), CFG, workdir)
    cfg = replace(replace_concurrency(HEBREW), document_timeout=1.7)
    outcome = read_both(pages, cfg, workdir, FakeClient({"default": flash()}), Slow(hydrogen()))
    assert outcome.failures == {}
    assert [outcome.results[n].text for n in (1, 2, 3)] == ["hydrogen", "flash", "flash"]
    # The first model's time and the second model's are kept apart.
    assert outcome.second.seconds >= 0.8 > outcome.first.seconds
    # Pages the second model had no time for are not counted as sent to it.
    assert outcome.read_again == 1


class HandwritingByTurn(TurningClient):
    """Reports handwriting only for the reading at ``seen_at`` rotation."""

    def __init__(self, needs, upright_says, sideways_says):
        super().__init__(needs)
        self.upright_says = upright_says
        self.sideways_says = sideways_says

    def transcribe(self, data, mime_type, prompt, deadline=None):
        result = super().transcribe(data, mime_type, prompt, deadline)
        result.handwriting = self.upright_says if result.rotation == 0 else self.sideways_says
        return result


def test_the_upright_reading_decides_about_handwriting(pdf_factory, workdir):
    first = HandwritingByTurn(needs=180, upright_says=("hebrew",), sideways_says=())
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, Recorder(hydrogen()))
    assert outcome.results[1].text == "hydrogen"
    first = HandwritingByTurn(needs=180, upright_says=(), sideways_says=("hebrew",))
    outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, Recorder(hydrogen()))
    assert (outcome.read_again, outcome.results[1].text) == (0, "read at 180")


EMPTY_AFTER_ALL = "the model found no text on the page, local OCR did"


def test_page_found_empty_after_all_goes_to_the_second_model(pdf_factory, workdir):
    outcome = DocumentResult(failures={1: EMPTY_AFTER_ALL})
    second = Recorder(hydrogen(text="שלום"))
    escalate_pages(one_scan(pdf_factory, workdir), outcome, HEBREW, workdir, time.monotonic() + 60, second)
    assert (outcome.failures, outcome.results[1].text) == ({}, "שלום")
    assert (outcome.rescued, outcome.rescue_tries, outcome.read_again) == (1, 1, 0)
    assert usage(outcome, "second") == (1, 20, 108)


def test_a_page_without_text_stays_failed_when_the_second_model_cannot_help(pdf_factory, workdir):
    """Notes alone are no rescue: local OCR and the review tag are worth more."""
    pages = one_scan(pdf_factory, workdir)
    for answer, note in (
        (hydrogen(text=""), "no text"),
        (hydrogen(text="[unleserlich]\n[page not reliably legible]"), "no text"),
        (GeminiError("HTTP 503", retryable=True, attempts=3), "HTTP 503 after 3 attempt(s)"),
    ):
        outcome = DocumentResult(failures={1: EMPTY_AFTER_ALL})
        escalate_pages(pages, outcome, HEBREW, workdir, time.monotonic() + 60, Recorder(answer))
        assert outcome.failures == {1: f"{EMPTY_AFTER_ALL}; gemini-4-hydrogen: {note}"}
        assert (outcome.results, outcome.rescue_tries, outcome.taken) == ({}, 1, 0)


def test_no_rescue_without_second_model_or_time(pdf_factory, workdir):
    pages = one_scan(pdf_factory, workdir)
    for cfg, seconds in ((CFG, 60), (replace(HEBREW, escalate_failed=False), 60), (HEBREW, 0.5)):
        outcome = DocumentResult(failures={1: EMPTY_AFTER_ALL})
        second = Recorder(hydrogen())
        escalate_pages(pages, outcome, cfg, workdir, time.monotonic() + seconds, second)
        assert second.seen == []
        assert (outcome.failures, outcome.rescue_tries) == ({1: EMPTY_AFTER_ALL}, 0)


def test_pages_without_text_go_to_the_second_model_first(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["scan", "scan"]), CFG, workdir)
    first = FakeClient({1: flash(), 2: GeminiError("HTTP 503", retryable=True, attempts=3)})
    second = Recorder(hydrogen("rescued"), hydrogen("read again"))
    outcome = read_both(pages, replace_concurrency(HEBREW), workdir, first, second)
    assert (outcome.results[2].text, outcome.results[1].text) == ("rescued", "read again")
    # The page copies kept for the second model are gone once it has read them.
    assert list(workdir.glob("page-*.pdf")) == []


def test_only_pages_the_second_model_may_need_keep_their_copy(pdf_factory, workdir):
    pages = analyse_pdf(pdf_factory(["scan", "scan", "scan", "scan"]), CFG, workdir)
    first = FakeClient(
        {
            1: flash(handwriting=()),
            2: flash(),
            3: flash(text="", handwriting=()),
            4: GeminiError("HTTP 503", retryable=True, attempts=3),
        },
    )
    read_pages(pages, replace_concurrency(HEBREW), workdir, first)
    # Read and done with, to be read again, found empty, failed.
    assert sorted(path.name for path in workdir.glob("page-*.pdf")) == [
        "page-00002.pdf",
        "page-00003.pdf",
        "page-00004.pdf",
    ]
    # Without a second model none stays.
    for path in workdir.glob("page-*.pdf"):
        path.unlink()
    pages = analyse_pdf(pdf_factory(["scan", "scan"]), CFG, workdir)
    read_pages(pages, CFG, workdir, FakeClient({1: flash(), 2: GeminiError("HTTP 503", retryable=True)}))
    assert list(workdir.glob("page-*.pdf")) == []


def test_usage_counts_readings_and_failed_requests():
    used = Usage()
    used.count(PageResult(text="a", rotation=0, attempts=2, input_tokens=10, output_tokens=2, thinking_tokens=3))
    used.count(GeminiError("HTTP 503", retryable=True, attempts=3))
    assert (used.attempts, used.input_tokens, used.output_tokens) == (5, 10, 5)


def test_has_text():
    from paperless_gemini_ocr.pipeline import has_text

    assert has_text("[handschriftlich] 300 [/handschriftlich]")
    assert has_text("שלום") and has_text("7") and has_text("Name: ________ Leon")
    assert not has_text("")
    assert not has_text("[unleserlich]\n[page not reliably legible]\n[Stempel] [ ] [X] [Spalte 2]")
    # In doubt a note: a page of nothing but brackets goes the safe way.
    assert not has_text("[PAID] [A-102]")
    # Lines to write on are no text either.
    assert not has_text("[illegible]\n________ ___")
    # A bracket longer than a note holds text.
    assert has_text("[" + "a" * 81 + "]")


def test_an_empty_first_reading_takes_whatever_the_second_reads(pdf_factory, workdir):
    first = FakeClient({"default": flash(text="")})
    for answer in ("[illegible]", "שלום"):
        outcome = read_both(one_scan(pdf_factory, workdir), HEBREW, workdir, first, Recorder(hydrogen(answer)))
        assert (outcome.results[1].text, outcome.taken) == (answer, 1)


def test_a_failed_page_does_not_hold_on_to_its_payload():
    """Failures are kept as text: a kept exception would keep the page's bytes alive."""
    import gc
    import weakref

    from paperless_gemini_ocr.pipeline import _in_parallel

    class Payload:
        pass

    refs = []
    alive = []

    def work(number):
        gc.collect()
        alive.append([ref() is not None for ref in refs])
        payload = Payload()
        refs.append(weakref.ref(payload))
        raise RuntimeError(f"failed with {payload}")

    done = _in_parallel([1, 2, 3], work, replace(CFG, concurrency=1))
    assert alive == [[], [False], [False, False]]
    assert done == ["RuntimeError"] * 3


def test_a_page_copy_that_will_not_go_does_not_cost_the_readings(pdf_factory, workdir, monkeypatch):
    from pathlib import Path

    pages = one_scan(pdf_factory, workdir)

    def refuse(self, missing_ok=False):
        raise PermissionError("read-only folder")

    monkeypatch.setattr(Path, "unlink", refuse)
    outcome = read_both(pages, HEBREW, workdir, FakeClient({"default": flash()}), Recorder(hydrogen()))
    assert (outcome.results[1].text, outcome.failures) == ("hydrogen", {})


def test_rescues_whose_turn_comes_too_late_are_not_started(pdf_factory, workdir):
    class Slow(Recorder):
        def transcribe(self, data, mime_type, prompt, deadline=None):
            time.sleep(1.0)
            return super().transcribe(data, mime_type, prompt, deadline)

    pages = analyse_pdf(pdf_factory(["scan", "scan"]), CFG, workdir)
    outcome = DocumentResult(failures={1: EMPTY_AFTER_ALL, 2: EMPTY_AFTER_ALL})
    second = Slow(hydrogen("שלום"))
    escalate_pages(pages, outcome, replace(HEBREW, concurrency=1), workdir, time.monotonic() + 1.8, second)
    assert len(second.seen) == 1
    assert (outcome.rescue_tries, outcome.failures) == (1, {2: EMPTY_AFTER_ALL})


def test_an_empty_answer_turned_down_still_counts_its_tokens(pdf_factory, workdir):
    text = "Invoice 12345 of 12 November, total 99.50 EUR net, payable within 14 days"
    pages = analyse_pdf(pdf_factory(["scan_text"], text=text), CFG, workdir)
    first = FakeClient({"default": flash(text="", handwriting=())})
    outcome = read_both(pages, HEBREW, workdir, first, Recorder(hydrogen(text="")))
    assert outcome.results == {}
    assert outcome.failures[1].endswith("; gemini-4-hydrogen: no text")
    assert (usage(outcome, "first"), usage(outcome, "second")) == ((1, 10, 5), (1, 20, 108))
    # Without a second model as well.
    outcome = read_pages(pages, CFG, workdir, first)
    assert (outcome.results, usage(outcome, "first")) == ({}, (1, 10, 5))
