# Gemini Interactions API 전환 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Gemini 프리셋의 생성 요청을 OpenAI 호환 `chat/completions`에서 Gemini **Interactions API**(`POST /v1beta/interactions`)로 교체한다.

**Architecture:** 변환·스트림 파싱을 순수 함수/클래스 모듈 `backend/models/gemini_interactions.py`에 모으고, `api_provider_backend.py`는 전송(헤더·URL·SSE 루프)만 담당한다. 어댑터는 기존 chat-completion 형태 dict(`choices[0].message.content`, `finish_reason`, `usage`)를 그대로 반환하므로 `run_h3_pipeline`과 프런트엔드는 수정하지 않는다. OpenAI/OpenRouter/Custom 프리셋 경로는 건드리지 않는다.

**Tech Stack:** Python ≥3.10 표준 라이브러리(`http.client`, `json`, `unittest`). Google GenAI SDK는 쓰지 않는다(`pyproject.toml`의 `dependencies = []` 유지).

**Spec:** 이 문서 §1 "조사 결과"(Gemini 공식 문서 기준).

## 1. 조사 결과 (TinyFish로 수집, 2026-12-02 기준)

출처: [Interactions API 개요](https://ai.google.dev/gemini-api/docs/interactions-overview)(2026-10-15 갱신), [API 레퍼런스](https://ai.google.dev/api/interactions-api), [May 2026 breaking changes](https://ai.google.dev/gemini-api/docs/interactions-breaking-changes-may-2026), [Thinking](https://ai.google.dev/gemini-api/docs/interactions/thinking), [Text generation](https://ai.google.dev/gemini-api/docs/interactions/text-generation), [Models](https://ai.google.dev/api/models).

| 항목 | 현재(OpenAI 호환) | Interactions |
|---|---|---|
| 상태 | 레거시 호환 계층 | 2026-06 GA, 신규 기능은 여기서만 출시 |
| Base URL | `.../v1beta/openai` | `.../v1beta` |
| 생성 | `POST chat/completions` | `POST interactions` |
| 인증 | `Authorization: Bearer` | `x-goog-api-key: <key>` (쿼리 `?key=` 금지) |
| 스키마 고정 | — | `Api-Revision: 2026-05-20` (2026-06-08 이후 헤더는 무시되나 공식 예제가 계속 전송) |
| 메시지 | `messages[]` (system/user/assistant) | `system_instruction`(문자열) + `input`(step 배열: `user_input`, `model_output`) |
| 이미지 | `image_url` 데이터 URI | `{"type":"image","data":<base64>,"mime_type":"image/jpeg"}` |
| 사고 | `reasoning_effort` | `generation_config.thinking_level` (`minimal/low/medium/high`), `thinking_summaries: auto/none` |
| 보존 | `store:false` (OpenAI 전용) | 기본 `store=true`(유료 55일 보관). `store:false` 필요 |
| 샘플링 | — | Gemini 4 / 3.6+ 는 `temperature/top_p/top_k` 무시 |
| 스트림 이벤트 | `choices[].delta` | `interaction.created`, `step.start`, `step.delta`, `step.stop`, `interaction.status_update`, `interaction.completed`, `error`, 끝에 `data: [DONE]` |
| 텍스트 위치 | `delta.content` | **`step.start`의 `step.content[].text`와 `step.delta`의 `delta.text`(type=`text`) 모두**. thought 스텝/`thought_signature` 델타는 무시 |
| 종료 상태 | `finish_reason` | `interaction.status`: `completed`, `incomplete`(max_tokens 등 잘림), `failed`, `cancelled`, `requires_action`, `requires_continuation`(+`continuation_token`) |
| 사용량 | `usage.prompt/completion_tokens` | `usage.total_input_tokens`, `total_output_tokens`, `total_thought_tokens`, `total_tokens` |
| 모델 목록 | `GET /openai/models` | 네이티브 `GET /v1beta/models?pageSize&pageToken` → `models[].{name:"models/…", inputTokenLimit, outputTokenLimit, supportedGenerationMethods[], thinking}` + `nextPageToken` |
| 모델별 thinking 수준 | — | `gemini-3.1-pro-preview`: low/medium/high, `gemini-3-pro-preview`: low/high, `gemini-2.5-*`: low/medium/high, `gemini-3-flash-preview`: 4단계 전부. 3.5/3.6/3.8/4 계열은 문서 표에 없음 |

## Global Constraints

- 표준 라이브러리만 사용한다. 새 의존성 금지.
- Gemini 프리셋의 `base_url`은 `https://generativelanguage.googleapis.com/v1beta` 고정(사용자 입력 불가, 기존 `PRESETS` 규칙 유지).
- 인증 헤더는 `x-goog-api-key`. API 키를 URL·페이로드·로그·에러 `details`에 넣지 않는다(기존 `test_provider_errors_are_normalized_without_echoing_request_content` 수준 유지).
- 요청에 항상 `"store": false`, `"stream": true`, 헤더 `Api-Revision: 2026-05-20`.
- `max_output_tokens`와 샘플링 파라미터는 보내지 않는다(기존 "출력 한도·샘플링은 provider 관리" 정책 유지).
- 요청 본문 상한 `GEMINI_MAX_REQUEST_BYTES = 20 MiB` 유지.
- `run_h3_pipeline`, `web/*.js`, `standalone/` 소스는 수정하지 않는다. (Standalone 앱 쪽 `upstream/` 복사본은 `scripts/build_standalone.ps1`로 재빌드해 반영한다.)
- 테스트 명령: `PYTHONPATH=tests/ci_stubs python -m unittest discover -s tests -p "test_*.py"` (PowerShell: `$env:PYTHONPATH="tests/ci_stubs"; python -m unittest discover -s tests -p "test_*.py"`).
- 커밋 메시지·docs·CHANGELOG는 저장소 관례대로 영어(Conventional Commits).

## Review Focus

사양이 암시하지만 개별 태스크 테스트가 놓치기 쉬운 항목 — 각 줄의 테스트가 해당 태스크에 포함돼 있다.

1. 모델 텍스트가 `step.start`의 `content`에 들어오고 이어서 `step.delta`가 붙는 경우 → 중복·누락 없이 순서대로 합쳐야 한다 (Task 2).
2. `status: incomplete`(max_tokens 등으로 잘림) → `finish_reason: "length"`로 매핑해야 파이프라인의 잘림 복구가 동작한다 (Task 2).
3. `thinking_level`을 모델이 지원하지 않는 값("minimal"을 3.1 Pro에)으로 보내면 400 → 지원 수준으로 보정한다 (Task 1).
4. 데이터 URI가 아닌 이미지 URL, 깨진 데이터 URI → 잘못된 요청을 보내지 말고 명확한 `ModelError`로 거절한다 (Task 1).
5. `interaction.completed`/`[DONE]` 없이 스트림이 끊기면 부분 출력을 정상 완료로 취급하면 안 된다 (Task 3).
6. 모델 목록이 `nextPageToken`으로 여러 페이지일 때 첫 페이지만 쓰면 모델이 누락된다 (Task 4).

## File Structure

- Create `backend/models/gemini_interactions.py` — 순수 변환/파싱 (`thinking_level_for`, `messages_to_interaction`, `build_payload`, `InteractionStream`).
- Create `tests/test_gemini_interactions.py` — 위 모듈 단위 테스트.
- Modify `backend/models/api_provider_backend.py` — 프리셋 URL, 헤더, SSE 공통 헬퍼 추출, `_request_interaction_stream`, 핸들러 분기, 모델 목록.
- Modify `tests/test_api_provider_backend.py` — fake 서버에 interactions/native models 추가, 기존 Gemini 테스트 갱신.
- Modify `docs/API_PROVIDERS.md`, `backend/models/README.md`, `README.md`, `CHANGELOG.md`.
- Create `scripts/smoke_gemini_interactions.py` — 실키 수동 스모크(Task 6).

---

### Task 1: 요청 변환 (순수 함수)

**Files:**
- Create: `backend/models/gemini_interactions.py`
- Test: `tests/test_gemini_interactions.py`

**Interfaces:**
- Produces:
  - `GEMINI_API_REVISION = "2026-05-20"`
  - `thinking_level_for(model_id: str, requested: str) -> str` — `models/` 접두사 허용. 표(§1)에 있는 모델은 지원 집합에서 *요청 이상 중 가장 낮은* 수준, 없으면 가장 높은 수준을 반환. 표에 없는 모델은 `requested` 그대로.
  - `messages_to_interaction(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]` — system 메시지(`name` 무시)는 `"\n\n"`으로 합쳐 첫 값, 없으면 `None`. user/assistant는 각각 `user_input` / `model_output` step. `content`가 str이면 text 한 개, list면 `text`/`image_url` 파트를 변환.
  - `build_payload(model_id: str, messages: list[dict[str, Any]], thinking_level: str) -> dict[str, Any]`

- [ ] **Step 1: Write the failing tests** in `tests/test_gemini_interactions.py`

```python
class ThinkingLevelTests(unittest.TestCase):
    def test_levels_are_adjusted_to_what_the_model_supports(self):
        cases = [
            ("gemini-3.1-pro-preview", "minimal", "low"),
            ("gemini-3-pro-preview", "medium", "high"),
            ("gemini-3-pro-preview", "low", "low"),
            ("models/gemini-2.5-flash", "minimal", "low"),
            ("gemini-3-flash-preview", "minimal", "minimal"),
            ("gemini-3.6-flash", "minimal", "minimal"),  # 표에 없는 모델은 그대로
        ]
        for model, requested, expected in cases:
            with self.subTest(model=model, requested=requested):
                self.assertEqual(thinking_level_for(model, requested), expected)

class MessageConversionTests(unittest.TestCase):
    def test_system_messages_join_and_names_are_dropped(self):
        system, steps = messages_to_interaction([
            {"role": "system", "name": "guide", "content": "A"},
            {"role": "system", "content": "B"},
            {"role": "user", "content": "brief"},
        ])
        self.assertEqual(system, "A\n\nB")
        self.assertEqual(steps, [{"type": "user_input", "content": [{"type": "text", "text": "brief"}]}])

    def test_assistant_turn_becomes_model_output(self):
        _, steps = messages_to_interaction([
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "draft"}, {"role": "user", "content": "fix"}])
        self.assertEqual([s["type"] for s in steps], ["user_input", "model_output", "user_input"])
        self.assertEqual(steps[1]["content"], [{"type": "text", "text": "draft"}])

    def test_image_data_uri_becomes_base64_image_content(self):
        _, steps = messages_to_interaction([{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]}])
        self.assertEqual(steps[0]["content"][1], {"type": "image", "data": "QUJD", "mime_type": "image/jpeg"})

    def test_non_data_or_malformed_image_urls_are_rejected(self):
        for url in ("https://example.com/a.png", "data:image/png,not-base64", "data:;base64,QUJD"):
            with self.subTest(url=url), self.assertRaises(ModelError) as caught:
                messages_to_interaction([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])
            self.assertEqual(caught.exception.code, "API_IMAGE_UNSUPPORTED")

    def test_no_system_message_returns_none(self):
        self.assertIsNone(messages_to_interaction([{"role": "user", "content": "x"}])[0])

class BuildPayloadTests(unittest.TestCase):
    def test_payload_shape_and_privacy_flags(self):
        payload = build_payload("models/gemini-3.6-flash", [
            {"role": "system", "content": "guide"}, {"role": "user", "content": "x"}], "medium")
        self.assertEqual(payload, {
            "model": "gemini-3.6-flash",
            "system_instruction": "guide",
            "input": [{"type": "user_input", "content": [{"type": "text", "text": "x"}]}],
            "stream": True,
            "store": False,
            "generation_config": {"thinking_level": "medium", "thinking_summaries": "none"},
        })

    def test_system_instruction_is_omitted_without_system_messages(self):
        self.assertNotIn("system_instruction", build_payload("m", [{"role": "user", "content": "x"}], "low"))
```

- [ ] **Step 2: Run to verify failure** — `python -m unittest tests.test_gemini_interactions -v` → `ImportError`/FAIL (모듈 없음).
- [ ] **Step 3: Implement** the four names above in `backend/models/gemini_interactions.py`. 데이터 URI는 정규식 `^data:(?P<mime>[\w.+-]+/[\w.+-]+);base64,(?P<data>.+)$`로 파싱, 불일치 시 `ModelError("API_IMAGE_UNSUPPORTED", ...)`(`from .contract import ModelError`). 모델별 지원 수준은 모듈 상수 dict(§1 표)로 둔다. `build_payload`는 `thinking_level_for`를 거친 값을 넣는다.
- [ ] **Step 4: Run to verify pass** — 같은 명령 → PASS.
- [ ] **Step 5: Commit** — `git add backend/models/gemini_interactions.py tests/test_gemini_interactions.py && git commit -m "feat(api): add Gemini Interactions request builder"`

---

### Task 2: 스트림 이벤트 누적기 (순수 클래스)

**Files:**
- Modify: `backend/models/gemini_interactions.py`
- Test: `tests/test_gemini_interactions.py`

**Interfaces:**
- Consumes: Task 1의 모듈, `ModelError`.
- Produces: `class InteractionStream` —
  - `feed(self, data: dict[str, Any]) -> None` (`data["event_type"]`로 분기; 알 수 없는 타입은 무시)
  - `@property text -> str`, `@property terminal -> bool` (`interaction.completed` 수신 여부)
  - `result(self) -> dict[str, Any]` — `{"choices":[{"message":{"content":text},"finish_reason":"stop"|"length"}],"usage":{"prompt_tokens":int,"completion_tokens":int}}`. `usage`가 없으면 `usage` 키 자체를 생략(전송 계층이 추정치로 대체).
  - 매핑: `completed`→`stop`, `incomplete`→`length`, `failed`/`cancelled`→`ModelError("API_STREAM_INTERRUPTED")`, `requires_action`/`requires_continuation`→`ModelError("API_CONTINUATION_UNSUPPORTED")`. `event_type=="error"`→`ModelError("API_STREAM_INTERRUPTED", message, {"partial_output": bool(text)})`. `completion_tokens = total_output_tokens + total_thought_tokens`.

- [ ] **Step 1: Write the failing tests**

```python
def _events(*, last_status="completed"):
    return [
        {"event_type": "interaction.created", "interaction": {"id": "i1", "status": "in_progress"}},
        {"event_type": "step.start", "index": 0, "step": {"type": "thought", "signature": "s", "summary": []}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "thought_signature", "signature": "zzz"}},
        {"event_type": "step.stop", "index": 0},
        {"event_type": "step.start", "index": 1,
         "step": {"type": "model_output", "content": [{"type": "text", "text": "Once upon"}]}},
        {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": " a time"}},
        {"event_type": "step.stop", "index": 1},
        {"event_type": "interaction.completed", "interaction": {"id": "i1", "status": last_status, "usage": {
            "total_input_tokens": 10, "total_output_tokens": 5, "total_thought_tokens": 3, "total_tokens": 18}}},
    ]

class InteractionStreamTests(unittest.TestCase):
    def _run(self, events):
        stream = InteractionStream()
        for event in events:
            stream.feed(event)
        return stream

    def test_text_in_step_start_and_delta_is_concatenated_and_thoughts_ignored(self):
        stream = self._run(_events())
        self.assertEqual(stream.text, "Once upon a time")
        self.assertTrue(stream.terminal)
        result = stream.result()
        self.assertEqual(result["choices"][0], {"message": {"content": "Once upon a time"}, "finish_reason": "stop"})
        self.assertEqual(result["usage"], {"prompt_tokens": 10, "completion_tokens": 8})

    def test_incomplete_maps_to_length(self):
        self.assertEqual(self._run(_events(last_status="incomplete")).result()["choices"][0]["finish_reason"], "length")

    def test_failed_and_continuation_statuses_raise(self):
        for status, code in (("failed", "API_STREAM_INTERRUPTED"), ("cancelled", "API_STREAM_INTERRUPTED"),
                             ("requires_continuation", "API_CONTINUATION_UNSUPPORTED"),
                             ("requires_action", "API_CONTINUATION_UNSUPPORTED")):
            with self.subTest(status=status), self.assertRaises(ModelError) as caught:
                self._run(_events(last_status=status)).result()
            self.assertEqual(caught.exception.code, code)

    def test_error_event_raises_with_partial_flag(self):
        stream = InteractionStream()
        stream.feed(_events()[4]); 
        with self.assertRaises(ModelError) as caught:
            stream.feed({"event_type": "error", "error": {"code": "x", "message": "upstream stopped"}})
        self.assertEqual(caught.exception.code, "API_STREAM_INTERRUPTED")
        self.assertTrue(caught.exception.details["partial_output"])

    def test_missing_completed_event_is_not_terminal(self):
        self.assertFalse(self._run(_events()[:-1]).terminal)

    def test_thought_only_stream_yields_empty_text(self):
        events = [e for e in _events() if e.get("index") != 1]
        self.assertEqual(self._run(events).text, "")
```

- [ ] **Step 2: Run to verify failure** — `python -m unittest tests.test_gemini_interactions -v` → FAIL (`InteractionStream` 미정의).
- [ ] **Step 3: Implement `InteractionStream`** per Interfaces. `step.start`는 `step.type == "model_output"`일 때만 `content[]`의 `type=="text"` 텍스트를 취하고, `step.delta`는 `delta.type == "text"`만 취한다. `ModelError.details` 속성 이름은 `backend/models/contract.py`에서 확인해 맞춘다.
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit** — `git commit -am "feat(api): parse Gemini Interactions stream events"` (신규 파일 포함 시 `git add` 먼저).

---

### Task 3: 전송 계층 연결 (헤더 · URL · SSE · 핸들러)

**Files:**
- Modify: `backend/models/api_provider_backend.py` (`PRESETS["gemini"]` 52-60행, `_headers` 358-370행, `_request_chat_completion_stream` 736-856행, `_ApiChatHandler.__call__` 173-211행)
- Test: `tests/test_api_provider_backend.py`

**Interfaces:**
- Consumes: `build_payload`, `InteractionStream`, `GEMINI_API_REVISION`.
- Produces:
  - `PRESETS["gemini"]["base_url"] == "https://generativelanguage.googleapis.com/v1beta"`.
  - `_headers`: `connection.preset == "gemini"`이면 `x-goog-api-key: <key>`와 `Api-Revision`을 넣고 `Authorization`은 넣지 않는다.
  - `ApiProviderBackend._stream_sse(self, connection: ApiConnection, suffix: str, payload: dict[str, Any], handle: Callable[[dict[str, Any]], None], has_partial: Callable[[], bool]) -> tuple[bool, str | None]` — 기존 `_request_chat_completion_stream`의 연결 보관/요청 크기 제한/POST/HTTP 오류 정규화/취소 확인/SSE `data:` 루프/예외 변환을 그대로 옮긴 공통 헬퍼. `[DONE]` 수신 여부와 `x-request-id`를 반환.
  - `ApiProviderBackend._request_interaction_stream(self, connection, payload) -> dict[str, Any]` — `_stream_sse(connection, "interactions", ...)` + `InteractionStream`. `terminal` 아니고 `[DONE]`도 없으면 `API_STREAM_INTERRUPTED`. 사용량이 없으면 기존처럼 `estimate_text_tokens`로 추정(`usage_source` 규칙 동일), `_request_count`/`_usage_sources`/`_provider_request_ids` 갱신.
  - `_ApiChatHandler.__call__`: `preset == "gemini"`이면 `build_payload(self.model_id, messages, self.connection.reasoning_effort)` → `_request_interaction_stream`. 그 외 프리셋은 기존 분기 유지(Gemini 전용 `reasoning_effort`/`stream_options` 줄 삭제).

- [ ] **Step 1: Run the existing suite first** — `python -m unittest tests.test_api_provider_backend -v` → 전부 PASS인지 확인(리팩터링 안전망).
- [ ] **Step 2: Write/adjust failing tests**
  - `_FakeApiHandler.do_POST`가 `/v1/interactions` 경로를 처리하도록 확장: 모델명별로 `slow-model`(취소), `incomplete`(completed 이벤트 없이 종료), `stream-error`(`error` 이벤트), `rate-limited`(429), 기본(Task 2의 `_events()`와 같은 정상 시퀀스 + `[DONE]`, 헤더 `X-Request-ID: chat-request`).
  - 신규 테스트:
    ```python
    def test_gemini_posts_interactions_with_key_header_revision_and_store_false(self):
        handler = _ApiChatHandler(self.backend, self._connection(preset="gemini", reasoning_effort="medium"), "gemini-3.6-flash")
        result = handler(messages=[{"role": "system", "content": "guide"}, {"role": "user", "content": "brief"}],
                         temperature=1.0, top_p=0.95, top_k=64, max_tokens=1536, seed=None, thinking=False)
        method, path, headers, payload = _FakeApiHandler.requests[-1]
        self.assertEqual(path, "/v1/interactions")
        self.assertEqual(headers["x-goog-api-key"], "secret-test-key")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(headers["Api-Revision"], "2026-05-20")
        self.assertIs(payload["store"], False)
        self.assertEqual(payload["generation_config"]["thinking_level"], "medium")
        for absent in ("messages", "reasoning_effort", "stream_options", "max_tokens", "temperature", "top_p", "top_k"):
            self.assertNotIn(absent, payload)
        self.assertEqual(result["choices"][0]["message"]["content"], "API_OK")
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")

    def test_gemini_stream_without_completion_is_rejected(self): ...   # model "incomplete" → API_STREAM_INTERRUPTED, partial_output True
    def test_gemini_stream_error_event_is_normalized(self): ...        # model "stream-error"
    def test_gemini_http_429_is_normalized_without_echoing_content(self): ...  # API_RATE_LIMITED, "private prompt" not in str(details)
    def test_gemini_cancel_stops_slow_stream(self): ...                # 기존 취소 테스트와 같은 방식, preset="gemini"
    ```
  - 기존 테스트 갱신: `test_gemini_adapter_reserves_reasoning_budget_and_omits_sampling`(556-586행)은 `payload["reasoning_effort"]` 대신 `payload["generation_config"]["thinking_level"]`를 검사하도록 바꾸고 이름을 `test_gemini_adapter_sends_thinking_level_and_omits_sampling`으로 변경. `test_auto_budget_does_not_send_pipeline_caps_to_any_provider`(523행)의 Gemini 케이스는 `max_tokens`/`max_completion_tokens` 부재를 그대로 통과해야 한다.
- [ ] **Step 3: Run to verify the new tests fail** (`/v1/interactions`로 가지 않으므로 FAIL).
- [ ] **Step 4: Implement** — 헬퍼 추출은 동작 변경 없이 이동만 한다. `_request_chat_completion_stream`은 `_stream_sse`를 호출하도록 줄이고, `has_partial`은 `lambda: bool(content_parts)`. 프리셋 `base_url`과 `_headers` 변경은 위 Interfaces대로.
- [ ] **Step 5: Run the whole file** — `python -m unittest tests.test_api_provider_backend -v` → 신규·기존 모두 PASS(OpenAI/OpenRouter/Custom 회귀 없음).
- [ ] **Step 6: Commit** — `git commit -am "feat(api): send Gemini generation requests through the Interactions API"`

---

### Task 4: 네이티브 모델 목록

**Files:**
- Modify: `backend/models/api_provider_backend.py` (`_fetch_models` 552-576행)
- Test: `tests/test_api_provider_backend.py`

**Interfaces:**
- Consumes: Task 3의 `_headers`(키 헤더), `_request_json`, `_api_path`.
- Produces: `ApiProviderBackend._fetch_gemini_models(self, connection: ApiConnection) -> list[dict[str, Any]]` — `GET {base}/models?pageSize=1000[&pageToken=…]`를 `nextPageToken`이 없을 때까지(최대 10페이지) 반복. 각 항목: `id = name.removeprefix("models/")`, `inputTokenLimit`→`input_token_limit`, `outputTokenLimit`→`output_token_limit`, `supportedGenerationMethods`에 `"generateContent"`가 없으면 제외. 결과는 기존 `_model_info` 입력 형태. `_fetch_models`는 `connection.preset == "gemini"`일 때 이 메서드로 위임한다(`connection_verified = True` 설정 유지).

- [ ] **Step 1: Write the failing test** — fake 서버에 `/gemini/v1/models` 추가(1페이지: `models/gemini-3.6-flash`{inputTokenLimit 1048576, outputTokenLimit 65536, methods ["generateContent"]}, `models/embedding-001`{methods ["embedContent"]}, `nextPageToken:"p2"`; 2페이지(`pageToken=p2`): `models/gemini-2.5-pro`).
  ```python
  def test_gemini_model_list_uses_native_endpoint_with_pagination(self):
      connection = self._connection(preset="gemini")
      connection.base_url = self.base_url.replace("/v1", "/gemini/v1")
      models = self.backend._fetch_models(connection)
      self.assertEqual([m["remote_model"] for m in models], ["gemini-3.6-flash", "gemini-2.5-pro"])
      self.assertEqual(models[0]["model_context_limit"], 1048576)
      self.assertEqual(models[0]["max_output_tokens"], 65536)
      self.assertEqual(models[0]["sampling_parameters"], [])
      gets = [r for r in _FakeApiHandler.requests if r[0] == "GET"]
      self.assertEqual(len(gets), 2)
      self.assertIn("pageToken=p2", gets[1][1])
      self.assertEqual(gets[0][2]["x-goog-api-key"], "secret-test-key")
  ```
- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement `_fetch_gemini_models`** per Interfaces.
- [ ] **Step 4: Run `python -m unittest tests.test_api_provider_backend -v`** → PASS (기존 `test_sampling_validation_uses_selected_model_metadata`의 `gemini → []` 단언 포함).
- [ ] **Step 5: Commit** — `git commit -am "feat(api): list Gemini models from the native endpoint"`

---

### Task 5: 문서·CHANGELOG·전체 회귀

**Files:**
- Modify: `docs/API_PROVIDERS.md`(3, 9, 14행), `backend/models/README.md`(12, 51-52행), `README.md`(68, 98행), `CHANGELOG.md`(최상단에 `## Unreleased` 추가)

- [ ] **Step 1: Update docs** — "Gemini는 OpenAI 호환 엔드포인트" 문구를 "Gemini Interactions API(`/v1beta/interactions`)"로 교체하고, 다음을 명시: `store: false`로 요청해 Google 측 대화 보관을 끔, Thinking 수준은 `thinking_level`로 전달되며 모델이 지원하지 않는 수준은 가장 가까운 지원 수준으로 보정됨, 키는 `x-goog-api-key` 헤더로만 전송. `API_PROVIDERS.md:14`의 "Gemini was validated live"는 Task 6 완료 전까지 "Gemini Interactions: pending live validation"으로 바꾼다.
- [ ] **Step 2: CHANGELOG** — `- Switched the Gemini preset to the Interactions API (store disabled, native model list).`
- [ ] **Step 3: 전체 회귀** — `PYTHONPATH=tests/ci_stubs python -m unittest discover -s tests -p "test_*.py"` → PASS. 이어서 `PYTHONPATH=standalone:standalone/h3_standalone/compat:. python -m unittest discover -s standalone/tests -p "test_*.py"` → PASS.
- [ ] **Step 4: `web/`에서 `API_STREAM_INTERRUPTED` 등 오류 코드를 매핑하는 곳을 grep**해 신규 코드 `API_CONTINUATION_UNSUPPORTED`, `API_IMAGE_UNSUPPORTED`가 일반 오류 문구로 표시되는지 확인(매핑 테이블이 있으면 항목 추가, 없으면 변경 없음).
- [ ] **Step 5: Commit** — `git commit -am "docs(api): describe the Gemini Interactions transport"`

---

### Task 6: 실키 수동 스모크 (미확정 항목 검증)

공식 문서만으로 확정되지 않은 동작은 실제 키로 확인해야 한다. 키는 사용자만 입력한다.

**Files:**
- Create: `scripts/smoke_gemini_interactions.py` — `GEMINI_API_KEY` 환경 변수를 읽어(개발 스크립트 한정, 앱 본체는 환경 변수를 읽지 않음) `ApiProviderBackend`로 아래를 순서대로 실행하고 PASS/FAIL만 출력(키·프롬프트 출력 금지).

- [ ] **Step 1:** 모델 목록 호출 → `gemini-3.6-flash` 포함 여부, 항목 수.
- [ ] **Step 2:** 텍스트 1회 스트리밍 → 비어 있지 않은 텍스트, `finish_reason == "stop"`, `usage` 보고.
- [ ] **Step 3:** 1×1 PNG 데이터 URI 이미지 입력 → 오류 없음.
- [ ] **Step 4:** 페이로드에 `generation_config.max_output_tokens = 16`을 직접 넣어 호출 → `finish_reason == "length"`(= 서버가 `incomplete`를 반환) 확인.
- [ ] **Step 5:** `thinking_level`을 `minimal`/`low`/`medium`/`high`로 각각 호출 → 모델별 400 여부 기록(보정 표에 없는 3.5/3.6/3.8/4 계열 확인).
- [ ] **Step 6:** user → `model_output` → user 순서의 3스텝 입력(`prompt_repair.py:138` 형태) → 오류 없음(thought signature 없는 평문 model_output 허용 여부).
- [ ] **Step 7:** 결과를 `docs/API_PROVIDERS.md`의 검증 문구에 반영하고 Task 5 Step 1에서 보류한 "validated live" 문구를 복구한 뒤 `git commit -am "docs(api): record Gemini Interactions live validation"`.

## 미확정 사항 (Task 6에서 해소)

1. `requires_continuation` + `continuation_token`(긴 디코딩 재개)의 정확한 재요청 규약이 문서에 없다. v1은 `API_CONTINUATION_UNSUPPORTED`로 명확히 실패시키고, 스모크에서 실제로 발생하면 별도 태스크로 재개 루프를 추가한다.
2. 네이티브 모델 목록의 `supportedGenerationMethods`에 Interactions 전용 표식이 있는지 불명. 문서화된 `generateContent`로 거르되, 스모크 Step 1에서 누락 모델이 없는지 확인한다.
3. `Api-Revision` 헤더는 2026-06-08 이후 무시된다고 문서에 적혀 있으나 공식 예제는 계속 전송한다. 그대로 유지하고, 스모크에서 헤더 유무와 무관하게 동작함을 확인하면 상수 제거를 검토한다.
4. 3.5/3.6/3.8/4 계열이 지원하는 `thinking_level` 집합은 표에 없다. 현재는 그대로 통과시키며 Step 5 결과로 표를 보강한다.

## Self-Review 결과

- **사양 커버리지:** 엔드포인트·인증·`Api-Revision`(T3), system/input/이미지 변환(T1), thinking_level·thinking_summaries·store(T1), 스트림 이벤트·텍스트 위치·상태·사용량(T2), 모델 목록(T4), 문서(T5), 미확정 검증(T6). 샘플링·`max_output_tokens` 미전송은 Global Constraints와 T3 테스트가 고정.
- **타입 일관성:** `build_payload`(T1) → T3 핸들러, `InteractionStream.result()`(T2) → T3 `_request_interaction_stream`, `_fetch_gemini_models`(T4) 이름이 일치한다.
- **비례:** 신규 코드는 모듈 1개와 전송 계층 수정이 전부이며, 프런트엔드·파이프라인 변경은 없다.
