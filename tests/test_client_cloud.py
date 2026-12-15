"""Mocked-transport tests for the CloudAPI client area: Cloud
operations, idempotency headers, the base_version concurrency token, and
error-code mapping (VERSION_CONFLICT and friends surface verbatim)."""

import pytest

from crowdcent_challenge import ChallengeClient, ClientError, CrowdCentAPIError

BASE_URL = "http://test.crowdcent.com/api"
TEST_API_KEY = "test_api_key_123"


@pytest.fixture
def client():
    return ChallengeClient("any-challenge", api_key=TEST_API_KEY, base_url=BASE_URL)


def test_list_cloud_recipes(client, requests_mock):
    requests_mock.get(
        f"{BASE_URL}/cloud/recipes/",
        json=[{"slug": "hello-cloud", "title": "Hello, Cloud"}],
    )
    assert client.list_cloud_recipes()[0]["slug"] == "hello-cloud"


def test_list_and_get_projects_are_account_scoped_not_challenge_scoped(
    client, requests_mock
):
    listed = requests_mock.get(f"{BASE_URL}/cloud/projects/", json=[])
    detail = requests_mock.get(
        f"{BASE_URL}/cloud/projects/abc123/",
        json={"id": "abc123", "latest_version": 3},
    )

    assert client.list_cloud_projects() == []
    assert client.get_cloud_project("abc123")["latest_version"] == 3
    # No challenge slug anywhere in the path.
    assert "any-challenge" not in listed.last_request.path
    assert "any-challenge" not in detail.last_request.path


def test_create_from_source_sends_filename_and_idempotency_header(
    client, requests_mock
):
    requests_mock.post(
        f"{BASE_URL}/cloud/projects/", json={"id": "abc123"}, status_code=201
    )

    client.create_cloud_project(
        "my-notebook",
        source="print('hi')\n",
        filename="daily.py",
        idempotency_key="create-1",
    )

    request = requests_mock.last_request
    assert request.json() == {
        "name": "my-notebook",
        "source": "print('hi')\n",
        "filename": "daily.py",
    }
    assert request.headers["Idempotency-Key"] == "create-1"


def test_create_from_recipe_sends_no_source_and_a_generated_key(client, requests_mock):
    requests_mock.post(
        f"{BASE_URL}/cloud/projects/", json={"id": "abc123"}, status_code=201
    )

    client.create_cloud_project("Dashboard", recipe="numerai-dashboard")
    body = requests_mock.last_request.json()
    assert body == {"name": "Dashboard", "recipe": "numerai-dashboard"}

    # No key passed, so the client minted one: the transport retry loop
    # replays with it, making a lost-response retry safe by default.
    first = requests_mock.last_request.headers["Idempotency-Key"]
    assert first.startswith("cc-") and len(first) <= 64

    # A second *call* is a genuinely new request, not a retry: fresh key.
    client.create_cloud_project("Dashboard", recipe="numerai-dashboard")
    assert requests_mock.last_request.headers["Idempotency-Key"] != first


def test_update_sends_the_base_version_token(client, requests_mock):
    requests_mock.patch(f"{BASE_URL}/cloud/projects/abc123/", json={"id": "abc123"})

    client.update_cloud_project(
        "abc123", files={"notebook.py": "print('v2')\n"}, base_version=1
    )

    assert requests_mock.last_request.json() == {
        "files": {"notebook.py": "print('v2')\n"},
        "base_version": 1,
    }


def test_archive_project_uses_existing_delete_without_decoding_empty_body(
    client, requests_mock
):
    request = requests_mock.delete(
        f"{BASE_URL}/cloud/projects/abc123/", status_code=204
    )
    assert client.archive_cloud_project("abc123") == {"archived": True}
    assert request.last_request.body is None


def test_output_folder_settings_preserve_explicit_false(client, requests_mock):
    requests_mock.patch(f"{BASE_URL}/cloud/projects/abc123/", json={"id": "abc123"})
    client.update_cloud_project(
        "abc123", store_project="models", share_store=False, publish_store=False
    )
    assert requests_mock.last_request.json() == {
        "store_project": "models",
        "share_store": False,
        "publish_store": False,
    }


def test_history_pruning_is_an_explicit_update_and_preserves_usage_response(
    client, requests_mock
):
    storage = {
        "used_bytes": 140,
        "source_bytes": 40,
        "output_bytes": 100,
        "current_output_bytes": 100,
        "history_bytes": 0,
    }
    requests_mock.patch(
        f"{BASE_URL}/cloud/projects/abc123/", json={"id": "abc123", "storage": storage}
    )
    result = client.update_cloud_project("abc123", prune_history=True)
    assert requests_mock.last_request.json() == {"prune_history": True}
    assert result["storage"] == storage
    client.update_cloud_project("abc123", name="Keep history")
    assert requests_mock.last_request.json() == {"name": "Keep history"}


def test_billing_forwards_account_storage_and_archived_project_usage(
    client, requests_mock
):
    storage = {
        "used_bytes": 140,
        "limit_bytes": 1024,
        "remaining_bytes": 884,
        "projects": [
            {
                "id": "abc123",
                "name": "Archived model",
                "archived": True,
                "used_bytes": 140,
                "source_bytes": 40,
                "output_bytes": 100,
                "current_output_bytes": 60,
                "history_bytes": 40,
            }
        ],
    }
    requests_mock.get(
        f"{BASE_URL}/cloud/billing/", json={"available_cents": 1000, "storage": storage}
    )
    assert client.get_cloud_billing()["storage"] == storage


def test_a_stale_save_surfaces_version_conflict_verbatim(client, requests_mock):
    requests_mock.patch(
        f"{BASE_URL}/cloud/projects/abc123/",
        status_code=409,
        json={
            "error": {
                "code": "VERSION_CONFLICT",
                "message": "This project is at version 3, not version 1.",
            }
        },
    )

    with pytest.raises(ClientError, match="VERSION_CONFLICT"):
        client.update_cloud_project(
            "abc123", files={"notebook.py": "x"}, base_version=1
        )


def test_run_pins_version_envelope_and_idempotency(client, requests_mock):
    requests_mock.post(
        f"{BASE_URL}/cloud/projects/abc123/runs/",
        json={"id": "run-uuid", "state": "queued"},
        status_code=201,
    )

    run = client.run_cloud_project(
        "abc123", version=2, envelope="m", idempotency_key="run-1"
    )

    assert run["state"] == "queued"
    request = requests_mock.last_request
    assert request.json() == {"envelope": "m", "version": 2}
    assert request.headers["Idempotency-Key"] == "run-1"


def test_run_sends_its_parameters(client, requests_mock):
    requests_mock.post(
        f"{BASE_URL}/cloud/projects/abc123/runs/",
        json={"id": "run-uuid", "state": "queued", "parameters": {"seed": 3}},
        status_code=201,
    )

    client.run_cloud_project("abc123", parameters={"seed": 3, "target": "30d"})

    assert requests_mock.last_request.json() == {
        "envelope": "s",
        "parameters": {"seed": 3, "target": "30d"},
    }


def test_run_without_a_key_still_sends_a_generated_one(client, requests_mock):
    requests_mock.post(
        f"{BASE_URL}/cloud/projects/abc123/runs/",
        json={"id": "run-uuid", "state": "queued"},
        status_code=201,
    )
    client.run_cloud_project("abc123")
    assert requests_mock.last_request.headers["Idempotency-Key"].startswith("cc-")


def test_get_cloud_run(client, requests_mock):
    requests_mock.get(
        f"{BASE_URL}/cloud/runs/run-uuid/",
        json={"id": "run-uuid", "state": "done", "live": False},
    )
    assert client.get_cloud_run("run-uuid")["live"] is False


def test_schedule_daily_and_on_release_bodies(client, requests_mock):
    requests_mock.put(
        f"{BASE_URL}/cloud/projects/abc123/schedule/",
        json={"armed": True, "trigger": "daily"},
    )

    client.schedule_cloud_project(
        "abc123", "run-uuid", trigger="daily", daily_at="13:30"
    )
    assert requests_mock.last_request.json() == {
        "run": "run-uuid",
        "trigger": "daily",
        "daily_at": "13:30",
        "timezone": "UTC",
    }

    client.schedule_cloud_project(
        "abc123",
        "run-uuid",
        trigger="on_inference_release",
        challenge="hyperliquid-ranking",
    )
    # No clock fields ride along on a release trigger.
    assert requests_mock.last_request.json() == {
        "run": "run-uuid",
        "trigger": "on_inference_release",
        "challenge": "hyperliquid-ranking",
    }


def test_schedule_weekly_and_monthly_bodies(client, requests_mock):
    requests_mock.put(
        f"{BASE_URL}/cloud/projects/abc123/schedule/",
        json={"armed": True, "trigger": "weekly"},
    )

    client.schedule_cloud_project(
        "abc123",
        "run-uuid",
        trigger="weekly",
        daily_at="02:00",
        weekday=0,
        timezone="UTC",
    )
    assert requests_mock.last_request.json() == {
        "run": "run-uuid",
        "trigger": "weekly",
        "daily_at": "02:00",
        "timezone": "UTC",
        "weekday": 0,
    }

    client.schedule_cloud_project(
        "abc123",
        "run-uuid",
        trigger="monthly",
        daily_at="07:30",
        day=31,
    )
    assert requests_mock.last_request.json() == {
        "run": "run-uuid",
        "trigger": "monthly",
        "daily_at": "07:30",
        "timezone": "UTC",
        "day": 31,
    }


def test_schedule_saved_code_needs_only_the_existing_put(client, requests_mock):
    schedule = requests_mock.put(
        f"{BASE_URL}/cloud/projects/abc123/schedule/",
        json={"armed": True, "version": 7, "entrypoint": "train.py"},
    )

    result = client.schedule_cloud_project("abc123", daily_at="02:00")

    assert result["version"] == 7
    assert schedule.last_request.json() == {
        "trigger": "daily",
        "daily_at": "02:00",
        "timezone": "UTC",
    }
    # No preliminary lookup or run creation is needed to arm saved code.
    assert [
        (request.method, request.path) for request in requests_mock.request_history
    ] == [
        ("PUT", "/api/cloud/projects/abc123/schedule/"),
    ]


def test_schedule_selected_code_preserves_false_and_empty_parameters(
    client, requests_mock
):
    schedule = requests_mock.put(
        f"{BASE_URL}/cloud/projects/abc123/schedule/",
        json={"armed": True},
    )

    client.schedule_cloud_project(
        "abc123",
        version=3,
        entrypoint="optimize.py",
        envelope="m",
        time_limit_minutes=90,
        parameters={},
        publish_store=False,
        trigger="monthly",
        day=31,
        daily_at="02:00",
        timezone="Europe/London",
    )

    assert schedule.last_request.json() == {
        "version": 3,
        "entrypoint": "optimize.py",
        "envelope": "m",
        "time_limit_minutes": 90,
        "parameters": {},
        "publish_store": False,
        "trigger": "monthly",
        "day": 31,
        "daily_at": "02:00",
        "timezone": "Europe/London",
    }


def test_schedule_unrun_prediction_after_optimizer(client, requests_mock):
    schedule = requests_mock.put(
        f"{BASE_URL}/cloud/projects/abc123/schedule/",
        json={"armed": True},
    )

    client.schedule_cloud_project(
        "abc123",
        entrypoint="predict.py",
        trigger="after",
        after="optimize.py",
        parameters={"target": "30d", "submit": False},
    )

    assert schedule.last_request.json() == {
        "entrypoint": "predict.py",
        "trigger": "after",
        "after": "optimize.py",
        "parameters": {"target": "30d", "submit": False},
    }
    assert requests_mock.call_count == 1


def test_schedule_mixed_mode_validation_surfaces_from_api(client, requests_mock):
    requests_mock.put(
        f"{BASE_URL}/cloud/projects/abc123/schedule/",
        status_code=400,
        json={"run": ["Choose a successful run or saved-code settings, not both."]},
    )

    with pytest.raises(
        ClientError, match="Choose a successful run or saved-code settings"
    ):
        client.schedule_cloud_project(
            "abc123",
            "run-uuid",
            daily_at="02:00",
            publish_store=False,
        )


def test_pause_schedule_returns_a_readable_ack(client, requests_mock):
    requests_mock.delete(f"{BASE_URL}/cloud/projects/abc123/schedule/", status_code=204)
    assert client.pause_cloud_project_schedule("abc123") == {"paused": True}


def test_get_cloud_billing_is_a_plain_read(client, requests_mock):
    requests_mock.get(
        f"{BASE_URL}/cloud/billing/",
        json={"available_cents": 1450, "purchased": {"available_cents": 1200}},
    )
    assert client.get_cloud_billing()["available_cents"] == 1450
    assert requests_mock.last_request.method == "GET"


@pytest.mark.parametrize("limit", [500, 0])
def test_update_cloud_billing_uses_existing_endpoint_and_preserves_zero(
    client, requests_mock, limit
):
    doc = {
        "storage": {"billing": {"monthly_limit_cents": limit, "enabled": bool(limit)}}
    }
    patch = requests_mock.patch(f"{BASE_URL}/cloud/billing/", json=doc)
    assert client.update_cloud_billing(storage_monthly_limit_cents=limit) == doc
    assert patch.last_request.json() == {"storage_monthly_limit_cents": limit}


def test_storage_disable_refusal_surfaces_without_retrying_a_different_cap(
    client, requests_mock
):
    patch = requests_mock.patch(
        f"{BASE_URL}/cloud/billing/",
        status_code=409,
        json={
            "detail": "Reduce stored files to your included allowance before turning off extra storage.",
            "code": "STORE_BOUND_EXCEEDED",
        },
    )
    with pytest.raises(ClientError, match="included allowance"):
        client.update_cloud_billing(storage_monthly_limit_cents=0)
    assert patch.call_count == 1


def test_a_folder_of_scripts_runs_by_name_and_chains(client, requests_mock):
    """Roo's repository: three scripts, one project; each runs by name with a
    time limit, and the schedule chains them in the folder's order."""
    create = requests_mock.post(
        f"{BASE_URL}/cloud/projects/", json={"id": "p1"}, status_code=201
    )
    run = requests_mock.post(
        f"{BASE_URL}/cloud/projects/p1/runs/", json={"id": "r1"}, status_code=201
    )
    schedule = requests_mock.put(
        f"{BASE_URL}/cloud/projects/p1/schedule/", json={"armed": True}
    )

    client.create_cloud_project(
        "roo",
        source="print('train')",
        filename="train_and_predict.py",
        files={"download_data.py": "print('download')", "submit.py": "print('submit')"},
        idempotency_key="k1",
    )
    client.run_cloud_project(
        "p1",
        envelope="m",
        time_limit_minutes=30,
        entrypoint="download_data.py",
        idempotency_key="k2",
    )
    client.schedule_cloud_project("p1", "r1", trigger="after", after="download_data.py")

    assert create.last_request.json()["files"] == {
        "download_data.py": "print('download')",
        "submit.py": "print('submit')",
    }
    assert create.last_request.json()["filename"] == "train_and_predict.py"
    assert run.last_request.json() == {
        "envelope": "m",
        "time_limit_minutes": 30,
        "entrypoint": "download_data.py",
    }
    assert schedule.last_request.json() == {
        "run": "r1",
        "trigger": "after",
        "after": "download_data.py",
    }


def test_read_and_download_pinned_project_files(client, requests_mock, tmp_path):
    endpoint = f"{BASE_URL}/cloud/projects/p1/files/"
    requests_mock.get(
        endpoint, json={"file": {"path": "helper.py", "text": "VALUE = 2"}}
    )
    assert (
        client.get_cloud_project_files("p1", path="helper.py", version=2)["file"][
            "text"
        ]
        == "VALUE = 2"
    )
    assert requests_mock.last_request.qs["version"] == ["2"]
    requests_mock.get(endpoint, content=b"model bytes")
    destination = tmp_path / "model.joblib"
    client.download_cloud_project_file(
        "p1", "models/best.joblib", str(destination), snapshot=12
    )
    assert destination.read_bytes() == b"model bytes"
    assert requests_mock.last_request.qs["snapshot"] == ["12"]
    assert requests_mock.last_request.qs["download"] == ["1"]


def test_signed_file_redirect_streams_without_forwarding_api_credentials(
    client, requests_mock, tmp_path
):
    import hashlib

    body = b"signed immutable model bytes"
    digest = hashlib.sha256(body).hexdigest()
    endpoint = f"{BASE_URL}/cloud/projects/p1/files/"
    signed_url = (
        "https://owned-bucket.storage.googleapis.com/blobs/digest?X-Goog-Signature=test"
    )
    authorize = requests_mock.get(
        endpoint, status_code=302, headers={"Location": signed_url}
    )
    download = requests_mock.get(
        signed_url, content=body, headers={"Content-Length": str(len(body))}
    )
    destination = tmp_path / "model.joblib"
    client.download_cloud_project_file(
        "p1", "models/model.joblib", str(destination), snapshot=12, sha256=digest
    )
    assert authorize.last_request.headers["Authorization"] == f"Api-Key {TEST_API_KEY}"
    assert authorize.last_request.qs["snapshot"] == ["12"]
    assert "Authorization" not in download.last_request.headers
    assert download.last_request.qs == {"x-goog-signature": ["test"]}
    assert destination.read_bytes() == body
    assert list(tmp_path.iterdir()) == [destination]
    assert client.session.headers["Authorization"] == f"Api-Key {TEST_API_KEY}"


def test_delete_edits_and_single_schedule_pause(client, requests_mock):
    requests_mock.patch(f"{BASE_URL}/cloud/projects/p1/", json={"latest_version": 3})
    client.update_cloud_project(
        "p1", base_version=2, files={"old.py": None, "predict.py": "print(1)"}
    )
    assert requests_mock.last_request.json()["files"] == {
        "old.py": None,
        "predict.py": "print(1)",
    }
    assert requests_mock.last_request.json()["base_version"] == 2
    requests_mock.delete(f"{BASE_URL}/cloud/projects/p1/schedule/", status_code=204)
    client.pause_cloud_project_schedule("p1", entrypoint="predict.py")
    assert requests_mock.last_request.qs == {"entrypoint": ["predict.py"]}


@pytest.mark.parametrize("interrupted", [False, True])
def test_failed_model_download_keeps_existing_file(
    client, tmp_path, monkeypatch, interrupted
):
    import requests

    destination = tmp_path / "best.joblib"
    destination.write_bytes(b"previous model")

    class Response:
        headers = {}
        closed = False

        def iter_content(self, chunk_size):
            yield b"new model first chunk"
            if interrupted:
                raise requests.exceptions.ChunkedEncodingError("connection lost")

        def close(self):
            self.closed = True

    response = Response()
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: response)
    with pytest.raises(CrowdCentAPIError):
        client.download_cloud_project_file(
            "p1", "models/best.joblib", str(destination), sha256="0" * 64
        )
    assert destination.read_bytes() == b"previous model"
    assert response.closed
    assert list(tmp_path.iterdir()) == [destination]


def test_upload_data_files_go_straight_to_storage_until_done(
    client, requests_mock, tmp_path
):
    """One call repeated: the first answer signs a PUT, the bytes go to the signed
    URL with exactly its headers and no API key, the second answer is the snapshot."""
    import base64
    import hashlib

    model = tmp_path / "model.joblib"
    model.write_bytes(b"\x80\x04model")
    body = model.read_bytes()
    entry = {
        "sha256": hashlib.sha256(body).hexdigest(),
        "md5": base64.b64encode(hashlib.md5(body).digest()).decode(),
        "size_bytes": len(body),
    }
    signed = (
        "https://bucket.storage.googleapis.com/blobs/" + entry["sha256"] + "?signed"
    )
    uploads = requests_mock.post(
        f"{BASE_URL}/cloud/projects/p1/files/uploads/",
        [
            {
                "json": {
                    "uploads": [
                        {
                            "path": "models/m.joblib",
                            "url": signed,
                            "headers": {
                                "Content-MD5": entry["md5"],
                                "x-goog-if-generation-match": "0",
                            },
                        }
                    ],
                    "snapshot": None,
                    "files": {},
                }
            },
            {
                "json": {
                    "uploads": [],
                    "snapshot": 7,
                    "files": {
                        "models/m.joblib": {
                            "sha256": entry["sha256"],
                            "size_bytes": len(body),
                        }
                    },
                }
            },
        ],
    )
    put = requests_mock.put(signed, status_code=200)

    answer = client.upload_cloud_project_files(
        "p1",
        {"models/m.joblib": model, "data/raw.bin": b"\x00\x01"},
        deleted=["old.csv"],
    )

    assert answer["snapshot"] == 7
    assert uploads.call_count == 2
    sent = uploads.request_history[0].json()
    assert (
        sent["entries"]["models/m.joblib"] == entry
        and sent["deleted"] == ["old.csv"]
        and "baseline" not in sent
    )
    assert sent["entries"]["data/raw.bin"]["size_bytes"] == 2
    assert uploads.request_history[1].json() == sent
    assert put.call_count == 1 and put.last_request.body == body
    assert put.last_request.headers["Content-MD5"] == entry["md5"]
    assert "Authorization" not in put.last_request.headers


def test_follow_head_and_history_keep_ride_their_requests(client, requests_mock):
    schedule = requests_mock.put(
        f"{BASE_URL}/cloud/projects/p1/schedule/",
        json={"version": 3, "follow_head": True, "behind": False},
    )
    client.schedule_cloud_project(
        "p1", trigger="daily", daily_at="13:00", follow_head=True
    )
    assert schedule.last_request.json()["follow_head"] is True
    client.schedule_cloud_project("p1", trigger="daily", daily_at="13:00")
    assert "follow_head" not in schedule.last_request.json()
    patch = requests_mock.patch(
        f"{BASE_URL}/cloud/projects/p1/", json={"store": {"history_keep": None}}
    )
    client.update_cloud_project("p1", history_keep=None)
    assert patch.last_request.json() == {"history_keep": None}
    client.update_cloud_project("p1", history_keep=5)
    assert patch.last_request.json() == {"history_keep": 5}
    client.update_cloud_project("p1", name="x")
    assert "history_keep" not in patch.last_request.json()


def test_errors_carry_status_code_fields_and_the_field_detail_in_the_message(
    client, requests_mock
):
    from crowdcent_challenge.exceptions import AuthenticationError, ClientError

    requests_mock.post(
        f"{BASE_URL}/cloud/projects/p1/files/uploads/",
        status_code=400,
        json={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Validation failed.",
                "fields": {
                    "entries": [
                        "hack.py: code goes through the files field of PATCH projects/<id>/, not the folder."
                    ]
                },
            },
        },
    )
    with pytest.raises(ClientError) as raised:
        client.upload_cloud_project_files("p1", {"hack.py": b"x = 1\n"})
    err = raised.value
    assert err.status_code == 400 and err.code == "VALIDATION_ERROR"
    assert err.fields["entries"][0].startswith("hack.py: code goes through")
    assert "hack.py: code goes through" in str(err)
    requests_mock.get(
        f"{BASE_URL}/cloud/projects/",
        status_code=403,
        json={
            "error": {
                "code": "KEY_NOT_CLOUD_ENABLED",
                "message": "Turn on Cloud for this key.",
            }
        },
    )
    with pytest.raises(AuthenticationError) as raised:
        client.list_cloud_projects()
    assert raised.value.code == "KEY_NOT_CLOUD_ENABLED"


def test_runs_can_be_listed_and_stopped(client, requests_mock):
    listed = requests_mock.get(
        f"{BASE_URL}/cloud/projects/p1/runs/", json=[{"id": "r1", "state": "starting"}]
    )
    assert client.list_cloud_runs("p1", limit=5)[0][
        "id"
    ] == "r1" and listed.last_request.qs["limit"] == ["5"]
    requests_mock.delete(
        f"{BASE_URL}/cloud/runs/r1/", json={"id": "r1", "state": "canceled"}
    )
    assert client.stop_cloud_run("r1")["state"] == "canceled"


def test_project_secrets_list_set_and_delete(client, requests_mock):
    requests_mock.get(
        f"{BASE_URL}/cloud/projects/p1/secrets/",
        json=[
            {
                "name": "API_KEY",
                "version": 1,
                "created_at": "2026-12-15T00:00:00Z",
                "updated_at": "2026-12-15T00:00:00Z",
            }
        ],
    )
    put = requests_mock.put(
        f"{BASE_URL}/cloud/projects/p1/secrets/API_KEY/",
        json={
            "name": "API_KEY",
            "version": 2,
            "rotated": True,
            "repinned_schedules": 1,
            "updated_at": "2026-12-15T01:00:00Z",
        },
    )
    requests_mock.delete(
        f"{BASE_URL}/cloud/projects/p1/secrets/API_KEY/",
        json={"name": "API_KEY", "paused_schedules": 1},
    )

    listed = client.list_cloud_project_secrets("p1")
    assert listed == [
        {
            "name": "API_KEY",
            "version": 1,
            "created_at": "2026-12-15T00:00:00Z",
            "updated_at": "2026-12-15T00:00:00Z",
        }
    ]

    res = client.set_cloud_project_secret("p1", "API_KEY", "super-secret")
    assert put.last_request.json() == {"plaintext": "super-secret"}
    assert res["version"] == 2 and res["rotated"] is True

    deleted = client.delete_cloud_project_secret("p1", "API_KEY")
    assert deleted == {"name": "API_KEY", "paused_schedules": 1}
