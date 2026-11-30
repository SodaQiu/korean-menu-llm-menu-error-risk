"""
GPT zero-shot repeated-run stability check.

Reads the fixed stability_sample_500.xlsx, uses GPT main-evaluation predictions
as Run 1, and performs Runs 2 and 3 with the same prompt, model parameters, and
structured output logic as the GPT main-evaluation script.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI

from stability_common import (
    OUTPUT_DIR,
    load_stability_sample,
    run_stability,
    validate_sample_against_main,
    validate_stability_coverage,
)


ZERO_SHOT_DIR = OUTPUT_DIR.parent.parent
if str(ZERO_SHOT_DIR) not in sys.path:
    sys.path.insert(0, str(ZERO_SHOT_DIR))

import run_gpt_zero_shot_main_evaluation_gpt as base


RESULTS_FILE = OUTPUT_DIR / "gpt_zero_shot_stability_results.xlsx"
API_CALL_LOG_FILE = OUTPUT_DIR / "gpt_zero_shot_stability_api_call_log.jsonl"


def sha256_text(value: str) -> str:
    """将文本转换为SHA256哈希，用于记录prompt内容而不保存原文。"""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def json_safe(value: Any) -> Any:
    """确保日志字段可以被JSON序列化，不能直接序列化时转成字符串。"""
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


class LoggingResponses:
    """包装OpenAI responses接口，在每次真实API调用后追加一条调用日志。"""

    def __init__(self, responses: Any, log_file: Any) -> None:
        """保存原始responses对象和日志路径，并从已有日志行数继续编号。"""
        self._responses = responses
        self._log_file = log_file
        self._call_index = self._existing_log_lines()
        self._success_count = self._existing_success_lines()

    def _existing_log_lines(self) -> int:
        """统计已有日志行数，保证断点续跑时call_index不会从1重新开始。"""
        if not self._log_file.exists():
            return 0
        return sum(1 for _ in self._log_file.open("r", encoding="utf-8"))

    def _existing_success_lines(self) -> int:
        """统计已有成功API响应数，用于控制台按50次间隔打印进度。"""
        if not self._log_file.exists():
            return 0
        success_n = 0
        with self._log_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("status") == "success":
                    success_n += 1
        return success_n

    def _append_log(self, record: dict[str, Any]) -> None:
        """将单次API调用记录追加写入JSONL日志文件。"""
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        with self._log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def create(self, **kwargs: Any) -> Any:
        """代理OpenAI responses.create调用，并打印/记录真实API请求状态。"""
        self._call_index += 1
        started_at = datetime.now(timezone.utc).isoformat()
        input_messages = kwargs.get("input", [])
        prompt_text = "\n".join(str(item.get("content", "")) for item in input_messages if isinstance(item, dict))
        tools = kwargs.get("tools", []) or []
        record = {
            "call_index": self._call_index,
            "started_at_utc": started_at,
            "model": kwargs.get("model"),
            "temperature": kwargs.get("temperature"),
            "max_output_tokens": kwargs.get("max_output_tokens"),
            "tool_choice": json_safe(kwargs.get("tool_choice")),
            "tool_names": [tool.get("name") for tool in tools if isinstance(tool, dict)],
            "prompt_sha256": sha256_text(prompt_text),
            "status": "started",
        }
        try:
            response = self._responses.create(**kwargs)
            record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            record["status"] = "success"
            record["response_type"] = type(response).__name__
            self._success_count += 1
            if self._success_count == 1 or self._success_count % 50 == 0:
                print(f"GPT API calls completed: {self._success_count}")
            return response
        except Exception as exc:
            record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            record["status"] = "error"
            record["error_type"] = type(exc).__name__
            record["error_message"] = str(exc)
            if not (isinstance(exc, TypeError) and "seed" in str(exc)):
                print(f"GPT API call {self._call_index} error: {type(exc).__name__}: {exc}")
            raise
        finally:
            self._append_log(record)


class LoggingOpenAIClient:
    """包装OpenAI客户端，仅替换responses接口以加入API调用日志。"""

    def __init__(self, client: OpenAI, log_file: Any) -> None:
        """保存原始OpenAI客户端，并用LoggingResponses包装其responses属性。"""
        self._client = client
        self.responses = LoggingResponses(client.responses, log_file)

    def __getattr__(self, name: str) -> Any:
        """其他属性和方法仍转发给原始OpenAI客户端，避免改变调用行为。"""
        return getattr(self._client, name)


def main() -> None:
    main_df = base.read_main_set()
    labels = base.validate_main_set(main_df)
    sampled_df = load_stability_sample(base)
    validate_sample_against_main(sampled_df, main_df, base)

    model = os.environ.get("OPENAI_MODEL", base.DEFAULT_OPENAI_MODEL)
    client = LoggingOpenAIClient(OpenAI(api_key=base.read_openai_api_key()), API_CALL_LOG_FILE)
    print(f"GPT API call log: {API_CALL_LOG_FILE}")
    predictions = run_stability(
        base=base,
        model_label="GPT",
        model=model,
        client=client,
        sampled_df=sampled_df,
        labels=labels,
        results_file=RESULTS_FILE,
    )
    validate_stability_coverage(predictions, sample_n=len(sampled_df))
    print(f"\nResults saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
