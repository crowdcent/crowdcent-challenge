import pytest
import requests
from unittest.mock import patch

from crowdcent_challenge.client import (
    ChallengeClient,
    CrowdCentAPIError,
    AuthenticationError,
    NotFoundError,
    ClientError,
    ServerError,
)

BASE_URL = "http://test.crowdcent.com/api"
TEST_SLUG = "test-challenge"
TEST_API_KEY = "test_api_key_123"

# --- Fixtures ---


@pytest.fixture
def client():
    """Provides a ChallengeClient instance initialized with a dummy key."""
    return ChallengeClient(
        challenge_slug=TEST_SLUG, api_key=TEST_API_KEY, base_url=BASE_URL
    )


@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    """Ensure no real API key is accidentally picked up from the environment."""
    monkeypatch.delenv("CROWDCENT_API_KEY", raising=False)
    monkeypatch.delenv("CROWDCENT_API_URL", raising=False)


# --- Authentication Tests ---


def test_client_init_with_api_key():
    """Test client initialization with API key provided directly."""
    client = ChallengeClient(
        challenge_slug=TEST_SLUG, api_key=TEST_API_KEY, base_url=BASE_URL
    )
    assert client.challenge_slug == TEST_SLUG
    assert client.api_key == TEST_API_KEY
    assert client.base_url == BASE_URL.rstrip("/")
    assert f"Api-Key {TEST_API_KEY}" in client.session.headers["Authorization"]


def test_client_init_with_env_var(monkeypatch):
    """Test client initialization with API key from environment variable."""
    monkeypatch.setenv("CROWDCENT_API_KEY", "env_api_key")
    client = ChallengeClient(challenge_slug=TEST_SLUG, base_url=BASE_URL)
    assert client.api_key == "env_api_key"
    assert "Api-Key env_api_key" in client.session.headers["Authorization"]


def test_client_base_url_from_env_var(monkeypatch):
    """The API address comes from CROWDCENT_API_URL when the caller names none."""
    monkeypatch.setenv("CROWDCENT_API_URL", "http://localhost:8080/api/")
    client = ChallengeClient(challenge_slug=TEST_SLUG, api_key=TEST_API_KEY)
    assert client.base_url == "http://localhost:8080/api"
    explicit = ChallengeClient(
        challenge_slug=TEST_SLUG, api_key=TEST_API_KEY, base_url=BASE_URL
    )
    assert explicit.base_url == BASE_URL


@patch("crowdcent_challenge.client.base.load_dotenv")
def test_client_init_with_dotenv(mock_load_dotenv, monkeypatch):
    """Test initialization with API key from .env file.

    Since we're testing the client's behavior, we simulate what load_dotenv would do
    rather than actually creating a file on disk.
    """

    # Mock out the environment after load_dotenv would have run
    def set_env_from_dotenv():
        monkeypatch.setenv("CROWDCENT_API_KEY", "dotenv_api_key")
        return True  # Indicate .env was found

    mock_load_dotenv.side_effect = set_env_from_dotenv

    client = ChallengeClient(challenge_slug=TEST_SLUG, base_url=BASE_URL)
    assert client.api_key == "dotenv_api_key"
    assert "Api-Key dotenv_api_key" in client.session.headers["Authorization"]
    mock_load_dotenv.assert_called_once()  # Verify load_dotenv was actually called


@patch("crowdcent_challenge.client.base.load_dotenv")
def test_client_init_no_key(mock_load_dotenv):
    """Test client initialization fails when no API key is found."""
    # Mock load_dotenv to do nothing (no .env file)
    mock_load_dotenv.return_value = None

    with pytest.raises(AuthenticationError, match="API key not provided"):
        ChallengeClient(challenge_slug=TEST_SLUG, base_url=BASE_URL)


@patch("crowdcent_challenge.client.base.load_dotenv")
def test_client_init_key_priority(mock_load_dotenv, monkeypatch):
    """Test API key priority: direct > env var > .env."""

    # Simulate .env file being read
    def set_env_from_dotenv():
        monkeypatch.setenv("CROWDCENT_API_KEY_FROM_DOTENV", "dotenv_api_key")
        return True

    mock_load_dotenv.side_effect = set_env_from_dotenv

    # 1. Direct key takes precedence
    monkeypatch.setenv("CROWDCENT_API_KEY", "env_api_key")
    client_direct = ChallengeClient(
        challenge_slug=TEST_SLUG, api_key="direct_key", base_url=BASE_URL
    )
    assert client_direct.api_key == "direct_key"

    # 2. Env var takes precedence over .env
    client_env = ChallengeClient(challenge_slug=TEST_SLUG, base_url=BASE_URL)
    assert client_env.api_key == "env_api_key"  # Not 'dotenv_api_key'

    # 3. .env is used if others aren't present
    monkeypatch.delenv("CROWDCENT_API_KEY")

    # We need a new mock since the API key is loaded during init
    with patch("crowdcent_challenge.client.base.load_dotenv") as new_mock:

        def set_dotenv_only():
            monkeypatch.setenv("CROWDCENT_API_KEY", "dotenv_api_key")
            return True

        new_mock.side_effect = set_dotenv_only
        client_dotenv = ChallengeClient(challenge_slug=TEST_SLUG, base_url=BASE_URL)
        assert client_dotenv.api_key == "dotenv_api_key"
        new_mock.assert_called_once()


# --- Challenge Methods Tests ---


def test_get_challenge_success(client, requests_mock):
    """Test successful retrieval of challenge details."""
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/"
    mock_data = {"name": "Test Challenge", "slug": TEST_SLUG, "description": "A test"}
    requests_mock.get(mock_url, json=mock_data)

    challenge = client.get_challenge()
    assert challenge == mock_data
    assert (
        requests_mock.last_request.headers["Authorization"] == f"Api-Key {TEST_API_KEY}"
    )


def test_get_challenge_not_found(client, requests_mock):
    """Test handling of 404 error when getting challenge details."""
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/"
    requests_mock.get(
        mock_url, status_code=404, json={"error": {"message": "Not Found"}}
    )

    with pytest.raises(NotFoundError, match="Resource not found"):
        client.get_challenge()


def test_switch_challenge(client):
    """Test switching the client to a new challenge slug."""
    assert client.challenge_slug == TEST_SLUG
    new_slug = "new-test-challenge"
    client.switch_challenge(new_slug)
    assert client.challenge_slug == new_slug


# --- Class Method Tests ---


def test_list_all_challenges_success(requests_mock, monkeypatch):
    """Test successful listing of all challenges via class method."""
    monkeypatch.setenv("CROWDCENT_API_KEY", "class_method_key")
    mock_url = f"{BASE_URL}/challenges/"
    mock_data = [
        {"name": "Challenge 1", "slug": "c1"},
        {"name": "Challenge 2", "slug": "c2"},
    ]
    requests_mock.get(mock_url, json=mock_data)

    challenges = ChallengeClient.list_all_challenges(base_url=BASE_URL)
    assert challenges == mock_data
    assert (
        requests_mock.last_request.headers["Authorization"]
        == "Api-Key class_method_key"
    )


@patch("crowdcent_challenge.client.base.load_dotenv")
def test_list_all_challenges_no_key(mock_load_dotenv):
    """Test class method fails if no API key is found."""
    # Mock load_dotenv to do nothing (no .env file)
    mock_load_dotenv.return_value = None

    with pytest.raises(AuthenticationError, match="API key not provided"):
        ChallengeClient.list_all_challenges(base_url=BASE_URL)


def test_list_all_challenges_auth_error(requests_mock):
    """Test class method handles authentication error."""
    mock_url = f"{BASE_URL}/challenges/"
    requests_mock.get(
        mock_url, status_code=401, json={"error": {"message": "Invalid key"}}
    )
    with pytest.raises(AuthenticationError, match="Authentication failed"):
        # Provide a dummy key that will be rejected by the mock
        ChallengeClient.list_all_challenges(api_key="rejected_key", base_url=BASE_URL)


# --- Error Handling Tests ---


@pytest.mark.parametrize(
    "status_code, exception_type, error_message",
    [
        (401, AuthenticationError, "Authentication failed"),
        (404, NotFoundError, "Resource not found"),
        (400, ClientError, "Client error"),
        (403, ClientError, "Client error"),  # Another 4xx
        (500, ServerError, "Server error"),
        (503, ServerError, "Server error"),  # Another 5xx
    ],
)
def test_request_error_handling(
    client, requests_mock, status_code, exception_type, error_message
):
    """Test the unified error handling for different HTTP status codes."""
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/"
    requests_mock.get(
        mock_url,
        status_code=status_code,
        json={"error": {"code": "TEST_CODE", "message": "Detailed error"}},
    )

    with pytest.raises(exception_type, match=error_message):
        client.get_challenge()


def test_request_non_json_error(client, requests_mock):
    """Test error handling when the error response is not JSON."""
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/"
    requests_mock.get(mock_url, status_code=400, text="Bad Request Text")

    with pytest.raises(ClientError, match="Bad Request Text"):
        client.get_challenge()


def test_request_connection_error(client, requests_mock):
    """Test handling of network-level errors."""
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/"
    requests_mock.get(mock_url, exc=requests.exceptions.ConnectTimeout)

    with pytest.raises(CrowdCentAPIError, match="Request failed"):
        client.get_challenge()


# --- Add tests for Training Data, Inference Data, Submissions, Downloads, Uploads below ---
# TODO: Add tests for list_training_datasets, get_training_dataset
# TODO: Add tests for download_training_dataset (success, errors, file writing)
# TODO: Add tests for list_inference_data, get_inference_data
# TODO: Add tests for download_inference_data (success, errors, file writing, 'current' date)
# TODO: Add tests for list_submissions, get_submission
# TODO: Add tests for submit_predictions (success, errors, file reading, format validation - mocked)

# --- Additional tests to improve coverage (downloads, date validation) ---


class _DummyStreamResponse:
    """Very small stub of `requests.Response` that only exposes iter_content and headers."""

    def __init__(self, content: bytes = b"dummy-data"):
        self._content = content
        self.headers = {"content-length": str(len(content))}

    def iter_content(self, chunk_size: int = 8192):  # noqa: D401 – simple generator
        yield self._content

    def close(self):
        pass

    # The client never calls `.json()` on streaming download responses, but we
    # include it to avoid accidental AttributeErrors in other cases.
    def json(self):  # pragma: no cover – not used in current tests
        return {}


def test_download_training_dataset_success(client, tmp_path, monkeypatch):
    """Ensure `download_training_dataset` streams bytes to disk correctly."""
    dest = tmp_path / "train.parquet"

    # Patch the private _request to avoid real HTTP and provide a controllable stream.
    monkeypatch.setattr(
        client, "_request", lambda *a, **k: _DummyStreamResponse(b"bytes")
    )

    client.download_training_dataset(version="1.0", dest_path=str(dest))

    assert dest.read_bytes() == b"bytes"


class _FakeStderr:
    def __init__(self, tty: bool):
        self.tty = tty
        self.written = []

    def isatty(self):
        return self.tty

    def write(self, s):
        self.written.append(s)

    def flush(self):
        pass


@pytest.mark.parametrize(
    "tty, ipykernel, enabled",
    [(True, False, True), (False, True, True), (False, False, False)],
)
def test_download_bar_only_draws_where_stderr_can(
    client, tmp_path, monkeypatch, tty, ipykernel, enabled
):
    """A terminal or Jupyter kernel gets the tqdm bar; piped output and job
    logs get nothing instead of one line per redraw."""
    import sys
    import types

    stderr = _FakeStderr(tty)
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.delitem(sys.modules, "marimo", raising=False)
    if ipykernel:
        monkeypatch.setitem(sys.modules, "ipykernel", types.ModuleType("ipykernel"))
    else:
        monkeypatch.delitem(sys.modules, "ipykernel", raising=False)
    monkeypatch.setattr(
        client, "_request", lambda *a, **k: _DummyStreamResponse(b"bytes")
    )

    dest = tmp_path / "train.parquet"
    client.download_training_dataset(version="1.0", dest_path=str(dest))

    assert dest.read_bytes() == b"bytes"
    assert any("Downloading train.parquet" in s for s in stderr.written) is enabled


def test_download_uses_marimo_progress_bar_in_marimo(client, tmp_path, monkeypatch):
    """marimo shows stderr in the cell console without redrawing on carriage
    returns, so inside a marimo notebook the download uses marimo's own bar
    and writes nothing to stderr."""
    import sys
    import types

    updates = []

    class FakeBar:
        def __init__(self, *, total, title, subtitle):
            self.args = (total, title, subtitle)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def update(self, increment=1):
            updates.append(increment)

    bars = []

    def progress_bar(**kwargs):
        bars.append(FakeBar(**kwargs))
        return bars[-1]

    marimo = types.ModuleType("marimo")
    marimo.running_in_notebook = lambda: True
    marimo.status = types.SimpleNamespace(progress_bar=progress_bar)
    monkeypatch.setitem(sys.modules, "marimo", marimo)
    stderr = _FakeStderr(True)
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(
        client, "_request", lambda *a, **k: _DummyStreamResponse(b"bytes")
    )

    dest = tmp_path / "train.parquet"
    client.download_training_dataset(version="1.0", dest_path=str(dest))

    assert dest.read_bytes() == b"bytes"
    assert [bar.args for bar in bars] == [(5, "Downloading train.parquet", "bytes")]
    assert updates == [5]
    assert stderr.written == []


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_download_survives_wasm_tqdm_lock_failure(client, tmp_path, monkeypatch):
    """Pyodide under marimo's WASM runtime: multiprocessing.RLock raises a
    RuntimeError subclass tqdm does not catch (plain Pyodide raises OSError,
    which it does). The client swaps in a threading lock via tqdm's public
    set_lock API before building the bar, so the download completes with a
    working bar and no half-initialised tqdm instance is left behind to emit
    an AttributeError from __del__ (the filterwarnings mark turns that into a
    failure)."""
    import gc
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tqdm.std import TqdmDefaultWriteLock
    from tqdm.std import tqdm as tqdm_cls

    class UnsupportedWasmConcurrencyError(RuntimeError):
        pass

    def unsupported(*args, **kwargs):
        raise UnsupportedWasmConcurrencyError(
            "multiprocessing.RLock is not supported by the Pyodide WASM process adapter"
        )

    dest = tmp_path / "train.parquet"
    monkeypatch.setattr(
        client, "_request", lambda *a, **k: _DummyStreamResponse(b"bytes")
    )

    with monkeypatch.context() as patch:
        # tqdm acquires th_lock before creating mp_lock and does not release it
        # when that constructor raises. Isolate that deliberately broken lock;
        # restoring the shared, still-held lock would deadlock later MCP workers.
        patch.setattr(TqdmDefaultWriteLock, "th_lock", threading.RLock())
        patch.delattr(tqdm_cls, "_lock", raising=False)
        patch.delattr(TqdmDefaultWriteLock, "mp_lock", raising=False)
        patch.setattr("multiprocessing.RLock", unsupported)

        client.download_training_dataset(version="1.0", dest_path=str(dest))
        gc.collect()  # surface any __del__ noise inside this test, not a later one

        assert dest.read_bytes() == b"bytes"
        assert isinstance(tqdm_cls.get_lock(), type(threading.RLock()))

    def other_thread_can_acquire():
        lock = TqdmDefaultWriteLock.th_lock
        acquired = lock.acquire(timeout=1)
        if acquired:
            lock.release()
        return acquired

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(other_thread_can_acquire).result(timeout=2)


class _ShortStreamResponse(_DummyStreamResponse):
    """Announces the full length but sends only part of the body, or breaks mid-stream."""

    def __init__(self, content: bytes, sent: int, broken: bool = False):
        super().__init__(content)
        self._sent = sent
        self._broken = broken

    def iter_content(self, chunk_size: int = 8192):
        yield self._content[: self._sent]
        if self._broken:
            raise requests.exceptions.ChunkedEncodingError("Connection broken")


@pytest.mark.parametrize("broken", [False, True])
def test_download_retries_a_short_download_until_it_is_whole(
    client, tmp_path, monkeypatch, broken
):
    """A download cut short starts again, and only the whole file lands at dest."""
    dest = tmp_path / "train.parquet"
    responses = iter(
        [
            _ShortStreamResponse(b"0123456789", sent=7, broken=broken),
            _ShortStreamResponse(b"0123456789", sent=3, broken=broken),
            _DummyStreamResponse(b"0123456789"),
        ]
    )
    sleeps = []
    monkeypatch.setattr(client, "_request", lambda *a, **k: next(responses))
    monkeypatch.setattr("crowdcent_challenge.client.base.time.sleep", sleeps.append)

    client.download_training_dataset(version="1.0", dest_path=str(dest))

    assert dest.read_bytes() == b"0123456789"
    assert sleeps == [2.0, 4.0]
    assert [p.name for p in tmp_path.iterdir()] == ["train.parquet"]


def test_download_that_stays_short_raises_a_clear_error(client, tmp_path, monkeypatch):
    """After the retries, a download that is still short raises and writes nothing."""
    dest = tmp_path / "train.parquet"
    calls = []

    def short(*a, **k):
        calls.append(1)
        return _ShortStreamResponse(b"0123456789", sent=4)

    monkeypatch.setattr(client, "_request", short)
    monkeypatch.setattr("crowdcent_challenge.client.base.time.sleep", lambda s: None)

    with pytest.raises(CrowdCentAPIError, match="Received 4 of 10 bytes"):
        client.download_training_dataset(version="1.0", dest_path=str(dest))

    assert len(calls) == 4
    assert list(tmp_path.iterdir()) == []


def test_inference_download_retries_a_short_download(client, tmp_path, monkeypatch):
    dest = tmp_path / "inf.parquet"
    responses = iter(
        [_ShortStreamResponse(b"abcdef", sent=2), _DummyStreamResponse(b"abcdef")]
    )
    monkeypatch.setattr(client, "_request", lambda *a, **k: next(responses))
    monkeypatch.setattr("crowdcent_challenge.client.base.time.sleep", lambda s: None)

    client.download_inference_data(release_date="2025-01-02", dest_path=str(dest))

    assert dest.read_bytes() == b"abcdef"


def test_parquet_without_a_length_is_checked_for_its_end_marker(
    client, tmp_path, monkeypatch
):
    """With no Content-Length, a parquet cut short is caught by its missing footer."""
    dest = tmp_path / "train.parquet"
    whole = b"PAR1" + b"x" * 20 + b"PAR1"
    cut, full = _DummyStreamResponse(whole[:15]), _DummyStreamResponse(whole)
    cut.headers = full.headers = {}
    responses = iter([cut, full])
    monkeypatch.setattr(client, "_request", lambda *a, **k: next(responses))
    monkeypatch.setattr("crowdcent_challenge.client.base.time.sleep", lambda s: None)

    client.download_training_dataset(version="1.0", dest_path=str(dest))

    assert dest.read_bytes() == whole


def test_compressed_download_is_not_held_to_its_encoded_length(
    client, tmp_path, monkeypatch
):
    """Content-Length counts gzip bytes, so a decoded body of another size is whole."""
    dest = tmp_path / "train.csv"
    response = _DummyStreamResponse(b"decoded-body")
    response.headers = {"content-length": "5", "content-encoding": "gzip"}
    monkeypatch.setattr(client, "_request", lambda *a, **k: response)

    client.download_training_dataset(version="1.0", dest_path=str(dest))

    assert dest.read_bytes() == b"decoded-body"


def test_challenge_slug_defaults_to_hyperliquid_ranking(monkeypatch):
    """An empty ChallengeClient() targets the hyperliquid-ranking challenge."""
    monkeypatch.setenv("CROWDCENT_API_KEY", TEST_API_KEY)
    assert ChallengeClient().challenge_slug == "hyperliquid-ranking"


def test_download_inference_data_success_current(client, tmp_path, monkeypatch):
    """Same as above but for the `current` inference period path."""
    dest = tmp_path / "inf.parquet"
    monkeypatch.setattr(
        client, "_request", lambda *a, **k: _DummyStreamResponse(b"xyz")
    )

    client.download_inference_data(release_date="current", dest_path=str(dest))
    assert dest.read_bytes() == b"xyz"


def test_get_inference_data_invalid_date_raises(client):
    """An invalid date format should raise `ClientError`."""
    with pytest.raises(ClientError):
        client.get_inference_data("not-a-date")


def test_download_inference_data_invalid_date_raises(client, tmp_path):
    """Same validation should happen for download helper."""
    with pytest.raises(ClientError):
        client.download_inference_data(
            release_date="13-2025-01", dest_path=str(tmp_path / "x.parquet")
        )


# --- submit_predictions tests ---


def _make_submission_parquet(tmp_path):
    """Create a minimal Parquet file usable as a submission payload."""
    import polars as pl

    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "pred_10d": [0.1, 0.2, 0.3],
            "pred_30d": [0.4, 0.5, 0.6],
        }
    )
    fp = tmp_path / "preds.parquet"
    df.write_parquet(fp)
    return str(fp)


def _multipart_form_fields(request):
    """Pull the requests-mock multipart body and return the textual form-field
    portions as a single decoded string. The parquet file part is binary, so
    we split on the boundary and skip parts that don't decode."""
    body = request.body
    if isinstance(body, str):
        return body
    boundary_header = request.headers.get("Content-Type", "")
    if "boundary=" not in boundary_header:
        return body.decode("latin-1", errors="ignore")
    boundary = "--" + boundary_header.split("boundary=", 1)[1]
    parts = body.split(boundary.encode("ascii"))
    decoded = []
    for part in parts:
        try:
            decoded.append(part.decode("utf-8"))
        except UnicodeDecodeError:
            continue
    return "\n".join(decoded)


def test_submit_predictions_default_payload(client, requests_mock, tmp_path):
    """A baseline submit without new params still works and sends defaults
    (is_experimental=false, notes="") on the wire."""
    fp = _make_submission_parquet(tmp_path)
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/submissions/"
    mock_response = {
        "id": 1,
        "status": "pending",
        "slot": 1,
        "is_experimental": False,
        "notes": "",
        "queued_for_next": True,
        "queue_error_code": None,
        "queue_error": None,
    }
    requests_mock.post(mock_url, json=mock_response, status_code=201)

    resp = client.submit_predictions(file_path=fp)
    assert resp == mock_response

    fields = _multipart_form_fields(requests_mock.last_request)
    assert 'name="slot"' in fields
    assert 'name="also_queue_next"' in fields
    assert 'name="is_experimental"' in fields
    assert 'name="notes"' in fields
    # Default values on the wire
    assert "true" in fields  # also_queue_next
    assert "false" in fields  # is_experimental


def test_submit_predictions_experimental_with_notes(client, requests_mock, tmp_path):
    """Setting is_experimental=True and notes='...' propagates to the form payload."""
    fp = _make_submission_parquet(tmp_path)
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/submissions/"
    mock_response = {
        "id": 42,
        "status": "pending",
        "slot": 2,
        "is_experimental": True,
        "notes": "transformer baseline",
        "queued_for_next": True,
        "queue_error_code": None,
        "queue_error": None,
    }
    requests_mock.post(mock_url, json=mock_response, status_code=201)

    resp = client.submit_predictions(
        file_path=fp,
        slot=2,
        is_experimental=True,
        notes="transformer baseline",
    )
    assert resp["is_experimental"] is True
    assert resp["notes"] == "transformer baseline"

    fields = _multipart_form_fields(requests_mock.last_request)
    assert "transformer baseline" in fields
    assert 'name="is_experimental"' in fields
    assert "true" in fields


def test_submit_predictions_partial_success_queue_rejected(
    client, requests_mock, tmp_path
):
    """Live save returns 200 with queue_error_code populated when the queue copy
    is rejected by the experimental constraint. The client surfaces the dict
    intact (no exception)."""
    fp = _make_submission_parquet(tmp_path)
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/submissions/"
    mock_response = {
        "id": 99,
        "status": "pending",
        "slot": 1,
        "is_experimental": True,
        "notes": "",
        "queued_for_next": False,
        "queue_error_code": "EXPERIMENTAL_QUEUE_REQUIRES_NON_EXP",
        "queue_error": "Queue a non-experimental prediction first.",
    }
    requests_mock.post(mock_url, json=mock_response, status_code=200)

    resp = client.submit_predictions(file_path=fp, is_experimental=True)
    assert resp["queued_for_next"] is False
    assert resp["queue_error_code"] == "EXPERIMENTAL_QUEUE_REQUIRES_NON_EXP"
    assert resp["queue_error"]


def _scores_page(results, next_page=None):
    return {
        "count": len(results),
        "next": next_page,
        "previous": None,
        "results": results,
    }


def _scored_sub(id, slot, release="2025-01-15", **extra):
    return {
        "id": id,
        "slot": slot,
        "inference_data_release_date": f"{release}T00:00:00Z",
        "submitted_at": f"{release}T14:05:00Z",
        "status": "evaluated",
        "is_experimental": False,
        "score_details": {"spearman_10d": 0.05},
        "percentile_details": {"composite_percentile": 72.0},
        **extra,
    }


def test_get_performance_keeps_its_columns_and_notes(client, requests_mock):
    """Your own rows keep the columns, in the order, they always had."""
    requests_mock.get(
        f"{BASE_URL}/challenges/{TEST_SLUG}/scores/",
        json=_scores_page(
            [
                _scored_sub(1, 1, notes="baseline"),
                _scored_sub(2, 2, notes="transformer trial", is_experimental=True),
            ]
        ),
    )

    rows = client.get_performance()

    assert list(rows[0]) == [
        "id",
        "slot",
        "release_date",
        "submitted_at",
        "status",
        "is_experimental",
        "notes",
        "score_spearman_10d",
        "composite_percentile",
    ]
    by_slot = {r["slot"]: r for r in rows}
    assert by_slot[1]["notes"] == "baseline"
    assert by_slot[2]["is_experimental"] is True


def test_get_performance_follows_every_page(client, requests_mock):
    url = f"{BASE_URL}/challenges/{TEST_SLUG}/scores/"
    mock = requests_mock.get(
        url,
        [
            {"json": _scores_page([_scored_sub(1, 1)], next_page=f"{url}?page=2")},
            {"json": _scores_page([_scored_sub(2, 1, release="2025-01-14")])},
        ],
    )

    rows = client.get_performance(user="alice")

    assert [r["id"] for r in rows] == [1, 2]
    assert [r.qs["page"] for r in mock.request_history] == [["1"], ["2"]]
    assert all(r.qs["user"] == ["alice"] for r in mock.request_history)
    assert "notes" not in rows[0]


def test_get_performance_daily_is_one_row_per_metric_and_day(client, requests_mock):
    sub = _scored_sub(
        7,
        1,
        status="pending",
        daily_score_details={
            "spearman_10d": {"day_11": 0.04, "day_2": 0.02, "day_10": 0.03},
            "spearman_30d": {"day_2": 0.01},
        },
        daily_percentile_details={"spearman_10d": {"day_10": 61.0}},
    )
    mock = requests_mock.get(
        f"{BASE_URL}/challenges/{TEST_SLUG}/scores/", json=_scores_page([sub])
    )

    rows = client.get_performance(user="alice", daily=True)

    assert mock.last_request.qs["daily"] == ["true"]
    assert [(r["metric"], r["day"], r["is_final"]) for r in rows] == [
        ("spearman_10d", 2, False),
        ("spearman_10d", 10, True),
        ("spearman_10d", 11, False),
        ("spearman_30d", 2, False),
    ]
    assert rows[1]["score"] == 0.03 and rows[1]["percentile"] == 61.0
    assert rows[0]["percentile"] is None
    assert rows[0]["id"] == 7 and rows[0]["release_date"] == "2025-01-15"
    assert rows[0]["status"] == "pending"


def test_download_to_a_csv_path_asks_for_csv(client, tmp_path, monkeypatch):
    """The destination's extension is the whole switch: .csv asks the API for CSV."""
    calls = []

    def fake_request(method, endpoint, **kwargs):
        calls.append(kwargs.get("params"))
        return _DummyStreamResponse(b"id,pred_10d\n")

    monkeypatch.setattr(client, "_request", fake_request)
    client.download_training_dataset(
        version="1.0", dest_path=str(tmp_path / "train.csv")
    )
    client.download_training_dataset(
        version="1.0", dest_path=str(tmp_path / "train.parquet")
    )

    assert calls == [{"as": "csv"}, None]
    assert (tmp_path / "train.csv").read_bytes() == b"id,pred_10d\n"


def test_submit_dataframe_travels_as_csv_by_default(
    client, requests_mock, tmp_path, monkeypatch
):
    """A dataframe submission is written as CSV, which every runtime can write."""
    import polars as pl

    monkeypatch.chdir(tmp_path)
    mock_url = f"{BASE_URL}/challenges/{TEST_SLUG}/submissions/"
    requests_mock.post(
        mock_url, json={"id": 1, "status": "pending", "slot": 1}, status_code=201
    )
    df = pl.DataFrame(
        {"id": ["a", "b"], "pred_10d": [0.1, 0.2], "pred_30d": [0.3, 0.4]}
    )

    client.submit_predictions(df=df)
    body = requests_mock.last_request.body
    assert b'filename="submission.csv"' in body
    assert b"id,pred_10d,pred_30d\na,0.1,0.3\n" in body
    assert not (tmp_path / "submission.csv").exists()  # temp file cleaned up

    client.submit_predictions(df=df, file_path=str(tmp_path / "preds.parquet"))
    assert b'filename="preds.parquet"' in requests_mock.last_request.body
    assert b"PAR1" in requests_mock.last_request.body
