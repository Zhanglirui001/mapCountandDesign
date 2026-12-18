"""Client for the SGLang ``/v1/systemone`` candidate-scoring service.

The deployment behind ``SYSTEMONE_BASE_URL`` is an SGLang model server that
exposes one extra route next to the OpenAI-compatible endpoints. A request
carries a textual ``state``, optional images and a set of questions; each
question lists its candidate answers as ``criteria``. The server does not
generate text: it scores every candidate against the state and answers with
the winner, the winner's probability and the full probability distribution.

That shape is what makes it usable for Node names. An open-ended vision model
can only be *asked* to return a schedule row, so a typo or an invented name
always stays possible. Here the answer is literally one of the supplied
names, and the probability says how sure the service is about that choice.

One Node crop is one TLS request. A single cut handshake used to cost that
Node its name, so transport failures are retried inside the Node-name step's
own budget, and every worker thread keeps one pooled session whose TLS
context is built once per CA bundle. The packaged interpreter ships an older
OpenSSL that re-parses the CA store on every connection, so building the
context per connection used to delay every handshake of a page; see
``shared_ssl_context``.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
import logging
import os
from random import random
import ssl
from threading import BoundedSemaphore, Lock, local
from time import monotonic, sleep
from typing import Any

import certifi
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.ssl_ import create_urllib3_context

from count_and_design.application.config import SystemOneNodeConfig

from ..llm.deadline import request_timeout, report_provider_status
from ..llm.types import LlmServiceError

logger = logging.getLogger(__name__)

_IMAGE_MIME_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp"}
)

# The hosted model publishes these image limits; it rejects a request that
# breaks them instead of shrinking the crop itself.
HOSTED_MIN_SIDE = 280
HOSTED_MAX_SIDE = 1568
HOSTED_MAX_BYTES = 16 * 1024 * 1024

# Only failures with no answer behind them are retried: an SSL EOF, a reset
# or a stream that never completes is the same question asked again, while an
# HTTP status is the server's answer and is reported as such.
_TRANSIENT_TRANSPORT_ERRORS = (
    requests.exceptions.SSLError,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
    # A response that never arrives is a transport failure too. The socket
    # timed out because the peer, the VPN or a middlebox stopped forwarding,
    # which is the same situation as a cut handshake.
    requests.exceptions.Timeout,
)
# Attempts per decision, including the first one. A page waits on every Node
# at once, so a retry storm is worse than one lost reading: two retries with
# jittered backoff clear the measured transient failures without piling on.
_DECISION_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 0.25
# An attempt with less budget than this cannot finish a handshake, so it is
# not started and the Node fails inside its own step instead.
_RETRY_MIN_BUDGET_SECONDS = 1.0
# No single attempt may spend the whole decision budget. A handshake that
# stalls until the socket timeout (a black-holed proxy, a VPN that never
# forwards) used to consume all 60 seconds, so the retry was skipped for lack
# of budget and the Node failed on the first transport failure - exactly when
# the retry was needed. Each attempt takes an even share of what is left, and
# the share is never smaller than this floor unless less budget remains.
_ATTEMPT_SHARE_FLOOR_SECONDS = 2.0

# One parsed CA store per bundle for the whole process. Building it is the
# expensive part on the interpreter the packaged build ships: OpenSSL 3.0
# re-parses every certificate (0.3-0.8 s for certifi's bundle), while 3.5
# caches the parsed store. urllib3 loads the bundle for every new connection,
# so a page's twenty-odd simultaneous requests serialise on that parse and
# their ClientHellos leave seconds late, long enough for the far end to drop
# them.
_SSL_CONTEXTS: dict[str, ssl.SSLContext] = {}
_SSL_CONTEXTS_LOCK = Lock()


def shared_ssl_context(bundle: str | None = None) -> ssl.SSLContext:
    """Return the process-wide TLS context for one CA bundle.

    The context is built once and then reused by every worker session. That
    keeps the CA store parse (see ``_SSL_CONTEXTS``) out of the connection
    path, where each request would otherwise pay it again while holding the
    GIL and delay every other in-flight handshake.

    ``bundle`` is the file requests would verify against; ``None`` means the
    certifi bundle requests uses when no environment override is set.
    """

    path = bundle or certifi.where()
    with _SSL_CONTEXTS_LOCK:
        context = _SSL_CONTEXTS.get(path)
        if context is None:
            context = create_urllib3_context()
            try:
                if os.path.isdir(path):
                    context.load_verify_locations(capath=path)
                else:
                    context.load_verify_locations(path)
            except OSError as exc:
                raise OSError(
                    f"Could not load the TLS CA bundle {path!r}: {exc}"
                ) from exc
            _SSL_CONTEXTS[path] = context
        return context


class _SharedContextAdapter(HTTPAdapter):
    """Adapter that pins one preloaded TLS context and never reloads its roots.

    ``requests`` hands urllib3 a CA bundle path per request; urllib3 parses
    it again for every new connection unless the connection was given a
    ready context and no bundle. Nulling the bundle here is safe because the
    pinned context already trusts exactly those roots and keeps
    ``check_hostname`` on.
    """

    def __init__(self, context: ssl.SSLContext, **kwargs: Any) -> None:
        self._shared_context = context
        super().__init__(**kwargs)

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        kwargs["ssl_context"] = self._shared_context
        super().init_poolmanager(*args, **kwargs)

    def cert_verify(self, conn: Any, url: str, verify: Any, cert: Any) -> None:
        super().cert_verify(conn, url, verify, cert)
        if verify:
            # The pinned context already carries these roots; leaving the
            # path on the connection would make urllib3 parse it per connect.
            conn.ca_certs = None
            conn.ca_cert_dir = None
            conn.ca_cert_data = None


class SystemOneError(RuntimeError):
    """Raised when the System One service cannot answer a decision."""


@dataclass(frozen=True)
class SystemOneChoice:
    """One answered choice question."""

    choice: str
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)
    usage: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )


class SystemOneClient:
    """Thread-safe client with one shared in-flight budget per instance."""

    def __init__(
        self,
        config: SystemOneNodeConfig,
        *,
        max_concurrency: int | None = None,
    ) -> None:
        concurrency = (
            config.max_concurrency if max_concurrency is None else max_concurrency
        )
        if concurrency <= 0:
            raise SystemOneError("System One concurrency must be greater than zero.")
        self._config = config
        self._slots = BoundedSemaphore(concurrency)
        self._sessions = local()
        logger.info(
            "systemone: client endpoint=%s model=%s concurrency=%d budget=%.1fs "
            "egress=%s openssl=%s",
            config.endpoint_url,
            config.model,
            concurrency,
            config.timeout,
            _describe_egress(config.endpoint_url),
            ssl.OPENSSL_VERSION,
        )

    @property
    def config(self) -> SystemOneNodeConfig:
        return self._config

    def choose(
        self,
        state: str,
        criteria: Mapping[str, str],
        *,
        images: Sequence[tuple[bytes, str]] = (),
        instructions: str | None = None,
        question: str = "answer",
        timeout: float | None = None,
    ) -> SystemOneChoice:
        """Score ``criteria`` against ``state`` and return the top candidate.

        Admission, the request and its transport retries share the Node-name
        step's budget. An explicit timeout is used only for standalone calls
        outside that step.
        """

        if not str(state).strip():
            raise SystemOneError("System One state is empty.")
        if not criteria:
            raise SystemOneError("System One criteria are empty.")
        clean_criteria: dict[str, str] = {}
        for label, description in criteria.items():
            name = str(label).strip()
            if not name:
                raise SystemOneError("A System One criterion has an empty label.")
            if name in clean_criteria:
                # JSON object keys are unique; a duplicate would silently
                # drop a candidate the caller believes was offered.
                raise SystemOneError(
                    f"System One criterion {name!r} was supplied twice."
                )
            clean_criteria[name] = str(description)

        body: dict[str, Any] = {
            "model": self._config.model,
            "questions": {
                question: {
                    "type": "choice",
                    "criteria": clean_criteria,
                    **(
                        {"instructions": instructions}
                        if instructions
                        else {}
                    ),
                }
            },
        }
        if not images:
            body["state"] = state
        elif self._config.hosted:
            # The hosted model rejects a top-level ``images`` list and reads
            # content parts inside ``state`` instead.
            body["state"] = [
                {"type": "text", "text": state},
                *(
                    self._hosted_image_part(image, mime_type)
                    for image, mime_type in images
                ),
            ]
        else:
            body["state"] = state
            body["images"] = [
                {"url": self._data_url(image, mime_type)}
                for image, mime_type in images
            ]

        limit = self._time_limit(timeout)
        deadline = monotonic() + limit
        if not self._slots.acquire(timeout=limit):
            raise SystemOneError(
                f"System One did not free a request slot within {limit:g}s."
            )
        try:
            report_provider_status("Calling System One")
            left = deadline - monotonic()
            if left <= 0:
                raise SystemOneError("System One step time limit was already exhausted.")
            payload = self._post(body, left)
        finally:
            self._slots.release()
        return self._parse_choice(payload, question)

    def _time_limit(self, timeout: float | None) -> float:
        try:
            return request_timeout(self._config.timeout if timeout is None else timeout)
        except LlmServiceError as exc:
            raise SystemOneError(str(exc)) from exc

    def _session(self) -> requests.Session:
        """One pooled session per worker thread.

        A page fans out over up to ``SYSTEMONE_MAX_CONCURRENCY`` threads and
        every Node used to open its own TLS connection, so one page could
        cost hundreds of handshakes in a burst - the pattern that surfaces
        as an intermittent handshake reset behind a proxy or a VPN. Keeping
        the connection lets a worker reuse it for its next crop; a
        ``requests.Session`` holds mutable request state and therefore
        cannot be shared between threads.
        """

        session = getattr(self._sessions, "session", None)
        if session is None:
            session = requests.Session()
            # requests resolves the bundle from REQUESTS_CA_BUNDLE /
            # CURL_CA_BUNDLE (or certifi) on every send; resolve it the same
            # way here so the pinned context trusts exactly those roots.
            verify = session.merge_environment_settings(
                self._config.endpoint_url, {}, False, True, None
            )["verify"]
            session.mount(
                "https://",
                _SharedContextAdapter(
                    shared_ssl_context(verify if isinstance(verify, str) else None)
                ),
            )
            self._sessions.session = session
        return session

    def _post(self, body: dict[str, Any], limit: float) -> dict[str, Any]:
        """Send one decision, retrying only transport failures.

        ``limit`` is what the owning step has left, so retries are paced
        inside it instead of adding a second budget of their own. Every
        attempt only gets a share of that limit: a stalled handshake that is
        allowed to run until the socket timeout would otherwise swallow the
        budget the retry needs.
        """

        logger.debug(
            "systemone: calling %s model=%s",
            self._config.endpoint_url,
            self._config.model,
        )
        started = monotonic()
        deadline = started + limit
        attempts = 0
        last_error: BaseException | None = None
        while attempts < _DECISION_ATTEMPTS:
            left = deadline - monotonic()
            if left <= 0:
                break
            attempts += 1
            timeout = self._attempt_timeout(
                left, _DECISION_ATTEMPTS - attempts + 1
            )
            try:
                response = self._session().post(
                    self._config.endpoint_url,
                    json=body,
                    headers=self._headers(),
                    timeout=timeout,
                )
            except _TRANSIENT_TRANSPORT_ERRORS as exc:
                last_error = exc
                pause = self._retry_pause(attempts, deadline)
                if pause is None:
                    break
                logger.info(
                    "systemone: attempt %d/%d failed (%s) %.2fs into the "
                    "budget; retrying in %.2fs",
                    attempts,
                    _DECISION_ATTEMPTS,
                    type(exc).__name__,
                    monotonic() - started,
                    pause,
                )
                sleep(pause)
                continue
            except requests.RequestException as exc:
                raise SystemOneError(
                    f"System One request failed: {exc}"
                ) from exc
            return self._payload(response)
        elapsed = monotonic() - started
        if last_error is None:
            raise SystemOneError(
                "System One step time limit was already exhausted."
            )
        logger.warning(
            "systemone: %d attempt(s) in %.1fs failed against %s (%s)",
            attempts,
            elapsed,
            self._config.endpoint_url,
            last_error,
        )
        skip = f" of {_DECISION_ATTEMPTS}" if attempts == 1 else ""
        raise SystemOneError(
            f"System One request failed after {attempts} "
            f"attempt{'' if attempts == 1 else 's'}{skip} in "
            f"{elapsed:.1f}s: {last_error}"
        ) from last_error

    def _attempt_timeout(
        self,
        remaining: float,
        attempts_left: int,
    ) -> float:
        """Timeout for one attempt inside the remaining seconds.

        The timeout is an even share of what is left rather than the whole
        budget, so a stalled attempt still leaves room for the retry; the
        last attempt keeps everything that remains. It also covers the
        connect phase: a TCP/TLS handshake that has not completed inside its
        own share would otherwise spend the budget the retry needs.
        """

        share = remaining / max(1, attempts_left)
        return min(remaining, max(share, _ATTEMPT_SHARE_FLOOR_SECONDS))

    @staticmethod
    def _retry_pause(attempt: int, deadline: float) -> float | None:
        """Backoff before the next attempt, or ``None`` when none can start."""

        if attempt >= _DECISION_ATTEMPTS:
            return None
        pause = _RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
        # Jitter keeps one page's simultaneous failures from retrying in step.
        pause *= 0.5 + random() / 2
        if deadline - monotonic() - pause < _RETRY_MIN_BUDGET_SECONDS:
            return None
        return pause

    @staticmethod
    def _payload(response: Any) -> dict[str, Any]:
        """Validate one response, rejecting anything outside the contract."""

        if not 200 <= response.status_code < 300:
            detail = response.text.strip()[:300]
            message = (
                f"System One server returned HTTP {response.status_code}"
            )
            if detail:
                message = f"{message}: {detail}"
            raise SystemOneError(message)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SystemOneError(
                "System One server returned invalid JSON."
            ) from exc
        if not isinstance(payload, dict):
            raise SystemOneError(
                "System One server returned an unsupported response."
            )
        return payload

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        return headers

    @staticmethod
    def _data_url(image: bytes, mime_type: str) -> str:
        if not image:
            raise SystemOneError("System One image bytes are empty.")
        normalized = mime_type.strip().lower()
        if normalized not in _IMAGE_MIME_TYPES:
            raise SystemOneError(
                f"Unsupported System One image mime type: {mime_type}"
            )
        encoded = base64.b64encode(image).decode("ascii")
        return f"data:{normalized};base64,{encoded}"

    @staticmethod
    def _hosted_image_part(image: bytes, mime_type: str) -> dict[str, Any]:
        """One ``state`` image part fitted to the hosted model's limits."""

        del mime_type  # The crop is re-encoded as PNG to fit those limits.
        fitted = _fit_hosted_image(image)
        return {
            "type": "image_url",
            "image_url": {"url": SystemOneClient._data_url(fitted, "image/png")},
        }

    @staticmethod
    def _parse_choice(
        payload: dict[str, Any],
        question: str,
    ) -> SystemOneChoice:
        answers = payload.get("answers")
        if not isinstance(answers, Mapping):
            raise SystemOneError(
                "System One response did not contain answers."
            )
        answer = answers.get(question)
        if not isinstance(answer, Mapping):
            raise SystemOneError(
                f"System One response did not answer {question!r}."
            )
        choice = answer.get("choice")
        if not isinstance(choice, str) or not choice.strip():
            raise SystemOneError(
                "System One answer did not name a chosen candidate."
            )
        confidence = answer.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            confidence = 0.0
        probabilities = answer.get("probabilities")
        usage = payload.get("usage")
        return SystemOneChoice(
            choice=choice,
            confidence=float(confidence),
            probabilities=(
                {
                    str(name): float(value)
                    for name, value in probabilities.items()
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                }
                if isinstance(probabilities, Mapping)
                else {}
            ),
            usage=dict(usage) if isinstance(usage, Mapping) else {},
            raw=payload,
        )


_clients: dict[tuple[str, str], SystemOneClient] = {}
_clients_lock = Lock()


def _describe_egress(url: str) -> str:
    """Name the proxy this endpoint resolves to, for support logs.

    requests silently honours HTTPS_PROXY/ALL_PROXY, and a managed laptop
    usually reaches the hosted service through one. A transport error
    behind that proxy is a network problem, not a service problem, so the
    packaged log has to say which egress the failing client was using.
    """

    try:
        proxies = requests.utils.get_environ_proxies(url)
    except Exception:  # noqa: BLE001 - diagnostics must never break a run
        return "unknown"
    if not proxies:
        return "direct"
    return ", ".join(
        f"{scheme}={proxy}" for scheme, proxy in sorted(proxies.items())
    )


def get_systemone_client(config: SystemOneNodeConfig) -> SystemOneClient:
    """Return the process-wide client for one endpoint/model pair.

    Recognition runs, and separate windows, would otherwise each get their
    own in-flight budget and quietly multiply the load on one GPU.
    """

    key = (config.endpoint_url, config.model)
    with _clients_lock:
        client = _clients.get(key)
        if client is None:
            client = SystemOneClient(config)
            _clients[key] = client
        return client


def _fit_hosted_image(image: bytes) -> bytes:
    """Scale and pad a crop so the hosted model accepts it.

    The hosted service takes PNG/JPEG up to 16 MiB and requires 280-1568
    pixels on each side, which also means at least 280x280 in total; it
    rejects a request that breaks those bounds rather than adapting the crop.
    Agent3 Node crops are often a few hundred pixels wide and one or two
    thousand tall, so the long side is scaled down to the limit and a short
    side is centred on a white canvas. Only new margin pixels are added, so
    the drawing itself is never redrawn.
    """

    if not image:
        raise SystemOneError("System One image bytes are empty.")
    try:
        with Image.open(BytesIO(image)) as source:
            picture = source.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - normalized domain error
        raise SystemOneError(
            f"System One image could not be decoded: {exc}"
        ) from exc
    if max(picture.size) > HOSTED_MAX_SIDE:
        picture.thumbnail(
            (HOSTED_MAX_SIDE, HOSTED_MAX_SIDE),
            Image.Resampling.LANCZOS,
        )
    if min(picture.size) < HOSTED_MIN_SIDE:
        canvas = Image.new(
            "RGB",
            (
                max(picture.width, HOSTED_MIN_SIDE),
                max(picture.height, HOSTED_MIN_SIDE),
            ),
            "white",
        )
        canvas.paste(
            picture,
            (
                (canvas.width - picture.width) // 2,
                (canvas.height - picture.height) // 2,
            ),
        )
        picture = canvas
    output = BytesIO()
    picture.save(output, format="PNG")
    fitted = output.getvalue()
    if len(fitted) > HOSTED_MAX_BYTES:
        raise SystemOneError(
            "System One image is larger than the hosted 16 MiB limit."
        )
    return fitted
