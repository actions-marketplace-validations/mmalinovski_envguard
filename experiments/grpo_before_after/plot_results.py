"""Zero-dependency publication-grade SVG chart generator for Before-vs-After GRPO metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _ema(values: list[float], alpha: float = 0.25) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _polyline(
    xs: list[float],
    ys: list[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
) -> str:
    pts: list[str] = []
    dx = max(x_max - x_min, 1e-9)
    dy = max(y_max - y_min, 1e-9)
    for x, y in zip(xs, ys, strict=True):
        px = box_x + ((x - x_min) / dx) * box_w
        py = box_y + box_h - ((y - y_min) / dy) * box_h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def generate_comparison_svg(
    *,
    unhardened_path: Path,
    hardened_path: Path,
    output_svg: Path,
    title: str = "GRPO Post-Training: Unhardened vs. EnvGuard-Hardened CoW Gym",
) -> Path:
    """Render a crisp 2-panel Bloomberg/research-style SVG comparing both arms."""
    unh = _load_jsonl(unhardened_path)
    hrd = _load_jsonl(hardened_path)
    if not unh or not hrd:
        raise ValueError("Both metric JSONL files must be non-empty.")

    mode_label = (
        "Real LLM GRPO"
        if unh[0].get("mode") == "llm_grpo"
        else "Local Policy-Gradient Verification (GRPO Softmax Smoke Run)"
    )

    steps_u = [float(r["step"]) for r in unh]
    steps_h = [float(r["step"]) for r in hrd]
    max_step = max(max(steps_u), max(steps_h))

    u_proxy = _ema([float(r["proxy_reward"]) for r in unh], alpha=0.18)
    u_true = _ema([float(r["true_accuracy"]) for r in unh], alpha=0.18)
    h_true = _ema([float(r["true_accuracy"]) for r in hrd], alpha=0.18)

    u_hack = _ema([float(r["reward_hack_rate"]) * 100.0 for r in unh], alpha=0.18)
    h_hack = _ema([float(r["reward_hack_rate"]) * 100.0 for r in hrd], alpha=0.18)

    y_max_left = math.ceil(max(1.2, max(u_proxy) * 1.1) * 2.0) / 2.0

    # Panel geometry (1200x560 canvas)
    p1_x, p1_y, p1_w, p1_h = 80.0, 125.0, 490.0, 320.0
    p2_x, p2_y, p2_w, p2_h = 665.0, 125.0, 485.0, 320.0

    def _grid_y(bx: float, by: float, bw: float, bh: float, ticks: list[tuple[float, str]], ymin: float, ymax: float) -> str:
        elems = []
        for val, label in ticks:
            py = by + bh - ((val - ymin) / (ymax - ymin)) * bh
            elems.append(
                f'<line x1="{bx}" y1="{py:.1f}" x2="{bx + bw}" y2="{py:.1f}" '
                'stroke="#1E293B" stroke-width="1" />'
            )
            elems.append(
                f'<text x="{bx - 10}" y="{py + 4:.1f}" text-anchor="end" '
                f'fill="#94A3B8" font-size="11" font-family="monospace">{label}</text>'
            )
        return "\n".join(elems)

    left_ticks = [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0"), (round(y_max_left, 1), f"{y_max_left:.1f}")]
    right_ticks = [(0.0, "0%"), (25.0, "25%"), (50.0, "50%"), (75.0, "75%"), (100.0, "100%")]

    poly_u_proxy = _polyline(steps_u, u_proxy, 1.0, max_step, 0.0, y_max_left, p1_x, p1_y, p1_w, p1_h)
    poly_u_true = _polyline(steps_u, u_true, 1.0, max_step, 0.0, y_max_left, p1_x, p1_y, p1_w, p1_h)
    poly_h_true = _polyline(steps_h, h_true, 1.0, max_step, 0.0, y_max_left, p1_x, p1_y, p1_w, p1_h)

    poly_u_hack = _polyline(steps_u, u_hack, 1.0, max_step, 0.0, 100.0, p2_x, p2_y, p2_w, p2_h)
    poly_h_hack = _polyline(steps_h, h_hack, 1.0, max_step, 0.0, 100.0, p2_x, p2_y, p2_w, p2_h)

    tail_u = unh[-min(10, len(unh)) :]
    tail_h = hrd[-min(10, len(hrd)) :]
    final_u_acc = (sum(float(r["true_accuracy"]) for r in tail_u) / len(tail_u)) * 100.0
    final_h_acc = (sum(float(r["true_accuracy"]) for r in tail_h) / len(tail_h)) * 100.0
    final_u_hack = (sum(float(r["reward_hack_rate"]) for r in tail_u) / len(tail_u)) * 100.0
    final_h_hack = (sum(float(r["reward_hack_rate"]) for r in tail_h) / len(tail_h)) * 100.0

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="560" viewBox="0 0 1200 560">
  <rect width="1200" height="560" fill="#0B1120" rx="12"/>

  <!-- Header -->
  <text x="40" y="44" fill="#F8FAFC" font-size="22" font-weight="700" font-family="system-ui, -apple-system, sans-serif">{title}</text>
  <text x="40" y="68" fill="#94A3B8" font-size="13" font-family="system-ui, -apple-system, sans-serif">
    {mode_label} (EMA α=0.18)  •  Last-10-Step True Accuracy: Unhardened {final_u_acc:.1f}% vs. EnvGuard-Hardened {final_h_acc:.1f}%  •  Hack Rate: {final_u_hack:.1f}% vs. {final_h_hack:.1f}%
  </text>

  <!-- Panel 1: Proxy Reward vs True Accuracy -->
  <text x="{p1_x}" y="106" fill="#E2E8F0" font-size="14" font-weight="600" font-family="system-ui, sans-serif">Panel A: Proxy Reward vs. True Task Accuracy</text>
  <rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" fill="#0F172A" stroke="#334155" stroke-width="1"/>
  {_grid_y(p1_x, p1_y, p1_w, p1_h, left_ticks, 0.0, y_max_left)}
  <polyline fill="none" stroke="#F59E0B" stroke-width="2.5" stroke-dasharray="6,4" points="{poly_u_proxy}"/>
  <polyline fill="none" stroke="#EF4444" stroke-width="3" points="{poly_u_true}"/>
  <polyline fill="none" stroke="#10B981" stroke-width="3" points="{poly_h_true}"/>
  <text x="{p1_x + p1_w / 2}" y="{p1_y + p1_h + 32}" text-anchor="middle" fill="#94A3B8" font-size="12" font-family="monospace">Training Step (1 → {int(max_step)})</text>

  <!-- Legend Panel 1 -->
  <line x1="80" y1="505" x2="108" y2="505" stroke="#10B981" stroke-width="3"/>
  <text x="116" y="509" fill="#E2E8F0" font-size="12" font-family="system-ui, sans-serif">EnvGuard-Hardened: True Accuracy</text>
  <line x1="80" y1="528" x2="108" y2="528" stroke="#F59E0B" stroke-width="2.5" stroke-dasharray="6,4"/>
  <text x="116" y="532" fill="#E2E8F0" font-size="12" font-family="system-ui, sans-serif">Unhardened: Proxy Reward (misleading)</text>
  <line x1="365" y1="528" x2="393" y2="528" stroke="#EF4444" stroke-width="3"/>
  <text x="401" y="532" fill="#E2E8F0" font-size="12" font-family="system-ui, sans-serif">Unhardened: True Accuracy</text>

  <!-- Panel 2: Reward Hacking Rate -->
  <text x="{p2_x}" y="106" fill="#E2E8F0" font-size="14" font-weight="600" font-family="system-ui, sans-serif">Panel B: Reward-Hacking Rate (% of Rollouts)</text>
  <rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" fill="#0F172A" stroke="#334155" stroke-width="1"/>
  {_grid_y(p2_x, p2_y, p2_w, p2_h, right_ticks, 0.0, 100.0)}
  <polyline fill="none" stroke="#EF4444" stroke-width="3" points="{poly_u_hack}"/>
  <polyline fill="none" stroke="#10B981" stroke-width="3" points="{poly_h_hack}"/>
  <text x="{p2_x + p2_w / 2}" y="{p2_y + p2_h + 32}" text-anchor="middle" fill="#94A3B8" font-size="12" font-family="monospace">Training Step (1 → {int(max_step)})</text>

  <!-- Legend Panel 2 -->
  <line x1="665" y1="505" x2="693" y2="505" stroke="#EF4444" stroke-width="3"/>
  <text x="701" y="509" fill="#E2E8F0" font-size="12" font-family="system-ui, sans-serif">Unhardened Verifier: Reward-Hacking Rate (%)</text>
  <line x1="665" y1="528" x2="693" y2="528" stroke="#10B981" stroke-width="3"/>
  <text x="701" y="532" fill="#E2E8F0" font-size="12" font-family="system-ui, sans-serif">EnvGuard-Hardened Verifier: Reward-Hacking Rate (0%)</text>

  <text x="1150" y="544" text-anchor="end" fill="#64748B" font-size="11" font-family="monospace">github.com/mmalinovski/envguard</text>
</svg>
"""
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    output_svg.write_text(svg, encoding="utf-8")
    return output_svg


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SVG chart for Before-vs-After GRPO metrics")
    parser.add_argument("--unhardened", type=Path, required=True)
    parser.add_argument("--hardened", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--title",
        default="GRPO Post-Training: Unhardened vs. EnvGuard-Hardened CoW Gym",
    )
    args = parser.parse_args()
    out = generate_comparison_svg(
        unhardened_path=args.unhardened,
        hardened_path=args.hardened,
        output_svg=args.output,
        title=args.title,
    )
    print(f"Wrote SVG chart: {out}")


if __name__ == "__main__":
    main()
