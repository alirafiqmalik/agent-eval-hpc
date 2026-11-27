import asyncio
import hashlib
import json
from dataclasses import dataclass
from time import perf_counter

import httpx


@dataclass(frozen=True)
class Call:
    kind: str
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    e2e_seconds: float
    ttft_seconds: float | None
    finish_reason: str | None
    sampling: dict


class ChatClient:
    def __init__(self, base_url: str, api_key: str):
        self.http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            # A request can wait in vLLM's queue before its first chunk arrives.
            timeout=httpx.Timeout(600.0, connect=30.0),
        )
        self.model: str | None = None

    async def _retry(self, request):
        for attempt in range(3):
            try:
                return await request()
            except httpx.HTTPStatusError as error:
                if error.response.status_code < 500 or attempt == 2:
                    raise
            except (httpx.NetworkError, httpx.ConnectTimeout, httpx.RemoteProtocolError):
                if attempt == 2:
                    raise
            await asyncio.sleep(0.25 * 2**attempt)

    async def discover_model(self) -> None:
        async def discover():
            response = await self.http.get("models")
            response.raise_for_status()
            return response.json()["data"][0]["id"]

        self.model = await self._retry(discover)

    async def complete(
        self,
        task_id: str,
        kind: str,
        prompt: str,
        max_tokens: int,
        *,
        enable_thinking: bool | None = False,
        reasoning_effort: str | None = None,
        seed_salt: str = "",
    ) -> Call:
        seed_input = f"{task_id}\0{kind}"
        if seed_salt:
            seed_input += f"\0{seed_salt}"
        seed = int.from_bytes(hashlib.sha256(seed_input.encode()).digest()[:4], "big")
        sampling = {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "seed": seed,
            "max_tokens": max_tokens,
        }
        if enable_thinking is not None:
            sampling["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if reasoning_effort is not None:
            sampling["reasoning_effort"] = reasoning_effort
        start = perf_counter()

        async def request():
            fragments = []
            usage = {}
            ttft = finish_reason = None
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
                "stream_options": {"include_usage": True},
                **sampling,
            }
            async with self.http.stream("POST", "chat/completions", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    usage = event.get("usage") or usage
                    for choice in event["choices"]:
                        finish_reason = choice.get("finish_reason") or finish_reason
                        if fragment := choice["delta"].get("content"):
                            if ttft is None:
                                ttft = perf_counter() - start
                            fragments.append(fragment)
                else:
                    raise httpx.RemoteProtocolError("Chat stream closed before [DONE]")
            return Call(
                kind=kind,
                text="".join(fragments),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                e2e_seconds=perf_counter() - start,
                ttft_seconds=ttft,
                finish_reason=finish_reason,
                sampling=sampling,
            )

        return await self._retry(request)
