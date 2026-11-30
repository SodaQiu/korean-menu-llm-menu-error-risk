"""
GPT fixed 5-shot repeated-run stability check.

Run 1 is read from the GPT few-shot main evaluation results. Runs 2 and 3 call
the same model again on the fixed 500-item stability sample.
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
    prepare_few_shot_base,
    run_stability,
    validate_sample_against_main,
    validate_stability_coverage,
)


FEW_SHOT_DIR = OUTPUT_DIR.parent.parent
if str(FEW_SHOT_DIR) not in sys.path:
    sys.path.insert(0, str(FEW_SHOT_DIR))

import run_gpt_few_shot_main_evaluation_gpt as few_base


RESULTS_FILE = OUTPUT_DIR / "gpt_few_shot_stability_results.xlsx"
API_CALL_LOG_FILE = OUTPUT_DIR / "gpt_few_shot_stability_api_call_log.jsonl"


def sha256_text(value: str) -> str:
    """把 prompt 文本转为 SHA256 哈希，日志只存哈希而不保存完整 prompt。"""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def json_safe(value: Any) -> Any:
    """把不能直接 JSON 序列化的值转成字符串，避免日志写入失败。"""
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


class LoggingResponses:
    """包装 OpenAI responses 接口，在每次真实 API 调用后追加一条 JSONL 日志。"""

    def __init__(self, responses: Any, log_file: Any) -> None:
        """保存原始 responses 对象和日志路径，并从已有日志行数继续编号。"""
        self._responses = responses
        self._log_file = log_file
        self._call_index = self._existing_log_lines()
        self._success_count = self._existing_success_lines()

    def _existing_log_lines(self) -> int:
        """统计已有日志行数，保证断点续跑时 call_index 不会从 1 重新开始。"""
        if not self._log_file.exists():
            return 0
        return sum(1 for _ in self._log_file.open("r", encoding="utf-8"))

    def _existing_success_lines(self) -> int:
        """统计已有成功响应数，用于按 50 次间隔打印进度。"""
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
        """把单次 API 调用记录追加写入 JSONL 日志文件。"""
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        with self._log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def create(self, **kwargs: Any) -> Any:
        """代理 OpenAI responses.create 调用，并记录请求配置、时间和成功/失败状态。"""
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
    """包装 OpenAI 客户端，仅替换 responses 属性以加入 API 调用日志。"""

    def __init__(self, client: OpenAI, log_file: Any) -> None:
        """保存原始 OpenAI 客户端，并用 LoggingResponses 包装其 responses 属性。"""
        self._client = client
        self.responses = LoggingResponses(client.responses, log_file)

    def __getattr__(self, name: str) -> Any:
        """其他属性和方法继续转发给原始 OpenAI 客户端，避免改变调用行为。"""
        return getattr(self._client, name)


def main() -> None:
    """运行 GPT few-shot 稳定性检验，并为 Run 2/3 的真实 API 请求写入调用日志。"""
    base, main_df, labels, _ = prepare_few_shot_base(few_base)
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
