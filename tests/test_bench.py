"""Mock only the HTTP transport, keep the real SSE reader and report."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import guard_bench as bench


class GuardBench(unittest.TestCase):
    def test_scoring(self):
        self.assertTrue(bench.score("ko", "오늘은 아주 좋습니다.", ""))
        self.assertFalse(bench.score("ko", "오늘은 非常 좋습니다.", ""))
        self.assertFalse(bench.score("ko", "오늘은 � 좋습니다.", ""))
        self.assertTrue(bench.score("copy", "중국어 非常", "중국어 非常"))
        self.assertFalse(bench.score("copy", "a b", "a  b"))
        self.assertFalse(bench.score("code", "print(cound)", "print(count)"))
        self.assertTrue(bench.score("code", "print( count )", "print(count)"))

    def test_paired_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in bench.MODE:
                args = SimpleNamespace(
                    dir=tmp,
                    mode=mode,
                    repeats=1,
                    url="http://unused",
                    tokens=256,
                    temperature=1,
                    model="fixture",
                )

                def respond(req, timeout, args=args):
                    item = json.loads(req.data)
                    i = item["seed"] - 1000
                    answer = "오늘입니다."
                    if i >= 0:
                        answer = bench.CASES[i][2] or answer
                    if i == 2 and args.mode != "apply":
                        answer = "�"
                    if i == 3 and args.mode == "apply":
                        answer = "mistake"
                    runtime = {
                        "tokens_per_second": 10.0,
                        "token_sha256": bench.sha(answer),
                    }
                    if args.mode != "off":
                        runtime["mg_guard"] = {
                            "mode": args.mode,
                            "windows": 1,
                            "hits": 1,
                            "thinking_hits": 1,
                            "kept": int(args.mode == "apply"),
                        }
                    chunks = [
                        {
                            "choices": [
                                {"delta": {"reasoning_content": "private reasoning"}}
                            ]
                        },
                        {
                            "choices": [
                                {"delta": {"content": answer}, "finish_reason": "stop"}
                            ],
                            "tensorfold": runtime,
                            "speculative": {"drafted": 4, "accepted": 2},
                        },
                        {
                            "usage": {"completion_tokens": 5, "prompt_tokens": 10},
                            "choices": [],
                        },
                    ]
                    return io.BytesIO(
                        (
                            "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
                            + "data: [DONE]\n\n"
                        ).encode()
                    )

                with patch.object(bench.urllib.request, "urlopen", side_effect=respond):
                    bench.run(args)
                self.assertNotIn(
                    "private reasoning", (root / f"{mode}.jsonl").read_text()
                )
            summary = bench.compare(root)
            self.assertTrue(summary["shadow_parity"])
            self.assertEqual(summary["apply"]["fixes"], 1)
            self.assertEqual(summary["apply"]["regressions"], 1)
            self.assertEqual(summary["apply"]["guard"]["kept"], len(bench.CASES))
            file = root / "shadow.jsonl"
            file.write_text("\n".join(file.read_text().splitlines()[1:]))
            with self.assertRaises(ValueError):
                bench.compare(root)


if __name__ == "__main__":
    unittest.main()
