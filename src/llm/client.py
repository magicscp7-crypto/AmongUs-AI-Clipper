from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from openai import OpenAI

from src.core.config import AppSettings


def _extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()
    # Try direct JSON first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try fenced ```json ... ```
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    # Fallback: first { ... last }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError(f"模型输出无法解析为 JSON:\n{text[:400]}")


class MultiRoleLLMClient:
    """OpenAI-compatible client supporting per-role base_url, api_key, and model."""

    def __init__(self, settings: AppSettings):
        self.settings = settings

    def is_configured(self, role: str) -> bool:
        _, api_key, _, _ = self.settings.llm.resolve_role(role)
        return bool(api_key and api_key.strip())

    def _client_for(self, role: str) -> tuple[OpenAI, str, float]:
        base_url, api_key, model, temperature = self.settings.llm.resolve_role(role)
        if not api_key:
            raise RuntimeError(
                f"角色 [{role}] 未配置 API Key。请在 Web UI 设置页或 config/settings.yaml 中填写 api_key。"
            )
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=self.settings.llm.timeout_seconds,
            max_retries=self.settings.llm.max_retries,
        )
        return client, model, temperature

    def chat_json(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        client, model, default_temp = self._client_for(role)
        resp = client.chat.completions.create(
            model=model,
            temperature=default_temp if temperature is None else temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content or ""
        return _extract_json_block(content)

    def vision_json(
        self,
        image_path: str | Path,
        prompt: str,
        system_prompt: str = "你是《Among Us》（TheOtherUs-Edited 中文版）界面视觉分析专家，请严格返回合法 JSON。",
    ) -> Dict[str, Any]:
        client, model, default_temp = self._client_for("vlm")
        img_bytes = Path(image_path).read_bytes()
        b64 = base64.b64encode(img_bytes).decode("ascii")
        ext = Path(image_path).suffix.lower().lstrip(".") or "jpeg"
        mime = "image/png" if ext == "png" else "image/jpeg"

        resp = client.chat.completions.create(
            model=model,
            temperature=default_temp,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                },
            ],
        )
        content = resp.choices[0].message.content or ""
        return _extract_json_block(content)
