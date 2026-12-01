"""统一多模态模型客户端：基于 OpenAI 兼容协议接入火山引擎方舟 Agent Plan（/api/plan/v3），支持图文输入与波动重试。"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


@dataclass
class LLMResponse:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    model: str = ""
    raw: Optional[Dict[str, Any]] = None


class LLMClient:
    def __init__(self, preset: Dict[str, Any]):
        self.preset = preset
        self.provider = preset.get("provider", "openai_compat")
        self.base_url = preset["base_url"].rstrip("/")
        self.model = preset["model"]
        self.api_key_env = preset.get("api_key_env", "")
        self.vision = bool(preset.get("vision", True))
        self.temperature = float(preset.get("temperature", 0.2))
        self.max_tokens = int(preset.get("max_tokens", 2048))
        self.timeout = int(preset.get("timeout", 90))
        self.extra_body = dict(preset.get("extra_body") or {})

    def _get_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        val = os.environ.get(self.api_key_env, "").strip()
        if not val:
            if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
                return ""
            raise RuntimeError(f"缺少环境变量 {self.api_key_env}，请先在本地 keys.env 或终端中配置")
        return val

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        image_bytes: Optional[bytes] = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        if self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_text, image_bytes)
        return self._call_openai_compat(system_prompt, user_text, image_bytes, json_mode=json_mode)

    def _call_openai_compat(
        self,
        system_prompt: str,
        user_text: str,
        image_bytes: Optional[bytes],
        json_mode: bool = False,
    ) -> LLMResponse:
        key = self._get_api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        if image_bytes and self.vision:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]
        else:
            user_content = user_text

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.extra_body:
            payload.update(self.extra_body)

        url = f"{self.base_url}/chat/completions"
        t0 = time.time()
        resp = None
        last_exc: Optional[Exception] = None
        for attempt, backoff in enumerate((3.0, 8.0, 0.0)):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code >= 400 and (self.extra_body or json_mode):
                    fallback_payload = dict(payload)
                    for k in list(self.extra_body.keys()) + ["response_format"]:
                        fallback_payload.pop(k, None)
                    resp = requests.post(url, headers=headers, json=fallback_payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and backoff > 0:
                    time.sleep(backoff)
                    continue
                break
            except requests.RequestException as exc:
                last_exc = exc
                if backoff > 0:
                    time.sleep(backoff)
                    continue
                raise RuntimeError(f"模型网络请求失败：{exc}") from exc
        if resp is None:
            raise RuntimeError(f"模型网络请求失败：{last_exc}")
        latency = time.time() - t0
        if resp.status_code >= 400:
            raise RuntimeError(f"模型接口报错 HTTP {resp.status_code}：{resp.text[:300]}")
        data = resp.json()
        msg = data["choices"][0]["message"]
        text = msg.get("content") or ""
        if isinstance(text, list):
            text = "\n".join(part.get("text", "") for part in text if isinstance(part, dict))
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text.strip(),
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_s=round(latency, 2),
            model=data.get("model", self.model),
            raw=data,
        )

    def _call_anthropic(
        self,
        system_prompt: str,
        user_text: str,
        image_bytes: Optional[bytes],
    ) -> LLMResponse:
        key = self._get_api_key()
        headers = {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }
        content: List[Dict[str, Any]] = []
        if image_bytes and self.vision:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
            )
        content.append({"type": "text", "text": user_text})

        payload = {
            "model": self.model,
            "system": system_prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": content}],
        }
        url = f"{self.base_url}/messages"
        t0 = time.time()
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        latency = time.time() - t0
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic 接口报错 HTTP {resp.status_code}：{resp.text[:300]}")
        data = resp.json()
        blocks = data.get("content") or []
        text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text.strip(),
            tokens_in=int(usage.get("input_tokens") or 0),
            tokens_out=int(usage.get("output_tokens") or 0),
            latency_s=round(latency, 2),
            model=data.get("model", self.model),
            raw=data,
        )


def parse_json_object(raw_text: str) -> Dict[str, Any]:
    """宽容解析模型输出的 JSON 动作块（支持 markdown 代码块包裹）。"""
    cleaned = raw_text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            s = part.strip()
            if s.startswith("json"):
                s = s[4:].strip()
            if s.startswith("{") and s.endswith("}"):
                return json.loads(s)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError(f"模型未返回有效 JSON 对象：{raw_text[:200]}")
