"""Run the self-contained local SLM-SS user interface on the loopback interface."""
from __future__ import annotations

import argparse
from pathlib import Path

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
                        help="Use NVIDIA CUDA or Apple MPS automatically. CPU is opt-in.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--offline", action="store_true", help="Require existing local checkpoints.")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare model files without starting the server.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    from backend.assets import prepare_assets
    if not args.prepare_only:
        from backend.inference import _device
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        device = _device(args.device).type
        if not (DEMO / "web/index.html").is_file():
            parser.error("Missing demo/web. Restore the bundled interface or run npm run build in demo/.")
        print(f"SLM-SS l_s · {device.upper()} · FP32", flush=True)
    prepare_assets(ROOT, offline=args.offline)
    if not args.prepare_only:
        from backend.server import serve
        serve(host="127.0.0.1", port=args.port, device=device)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"SLM-SS: {exc}") from None
