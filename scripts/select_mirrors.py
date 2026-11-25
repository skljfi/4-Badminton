"""Select the fastest reachable Python and PyTorch package mirrors."""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


PYPI = [
    ("NJU", "https://mirrors.nju.edu.cn/pypi/web/simple", "https://mirrors.nju.edu.cn/pypi/web/simple/pip/"),
    ("Aliyun", "https://mirrors.aliyun.com/pypi/simple", "https://mirrors.aliyun.com/pypi/simple/pip/"),
    ("Tsinghua", "https://pypi.tuna.tsinghua.edu.cn/simple", "https://pypi.tuna.tsinghua.edu.cn/simple/pip/"),
    ("PyPI Official", "https://pypi.org/simple", "https://pypi.org/simple/pip/"),
]


def torch_candidates(channel):
    return [
        ("NJU", f"https://mirrors.nju.edu.cn/pytorch/whl/{channel}",
         f"https://mirrors.nju.edu.cn/pytorch/whl/{channel}/torch/"),
        ("Aliyun", f"https://mirrors.aliyun.com/pytorch-wheels/{channel}",
         f"https://mirrors.aliyun.com/pytorch-wheels/{channel}/"),
        ("PyTorch Official", f"https://download.pytorch.org/whl/{channel}",
         f"https://download.pytorch.org/whl/{channel}/torch/"),
    ]


def probe(candidate):
    name, base, url = candidate
    started = time.perf_counter()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Good-Badminton-Installer/1.0"})
        with urllib.request.urlopen(request, timeout=8) as response:
            response.read(65536)
        return {"name": name, "url": base, "seconds": round(time.perf_counter() - started, 3)}
    except Exception as exc:
        return {"name": name, "url": base, "seconds": 9999, "error": str(exc)}


def fastest(candidates):
    results = []
    with ThreadPoolExecutor(max_workers=len(candidates)) as executor:
        futures = [executor.submit(probe, candidate) for candidate in candidates]
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["seconds"])
    available = [item for item in results if "error" not in item]
    return (available[0] if available else results[0]), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch-channel", default="cpu")
    args = parser.parse_args()
    pypi, pypi_results = fastest(PYPI)
    torch, torch_results = fastest(torch_candidates(args.torch_channel))
    print(json.dumps({
        "pypi": pypi,
        "torch": torch,
        "tests": {"pypi": pypi_results, "torch": torch_results},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
